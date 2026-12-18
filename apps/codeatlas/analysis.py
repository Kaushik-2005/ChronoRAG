"""Located Python syntax observations. These do not establish runtime execution."""

import ast
from dataclasses import dataclass
from pathlib import PurePosixPath

from chronorag.errors import ContractError

from .extraction import Relation

VERSION = "codeatlas:python-ast-3.12:located:v2"


@dataclass(frozen=True)
class Observation:
    relation: Relation
    start_line: int
    end_line: int


@dataclass(frozen=True)
class Notice:
    code: str
    line: int
    target: str


@dataclass(frozen=True)
class Analysis:
    observations: tuple[Observation, ...] = ()
    notices: tuple[Notice, ...] = ()


def module_name(path: str) -> str:
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts and parts[0] == "src":
        parts.pop(0)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def analyze(path: str, text: str, files: set[str]) -> Analysis:
    if not path.endswith(".py"):
        return Analysis()
    if len(text.encode("utf-8")) > 65536:
        raise ContractError("Python analysis exceeds 64 KiB")
    try:
        tree = ast.parse(text, filename=path)
    except (SyntaxError, RecursionError, ValueError) as error:
        raise ContractError("selected Python source cannot be parsed") from error
    modules: dict[str, list[str]] = {}
    for selected in sorted(files):
        if selected.endswith(".py"):
            modules.setdefault(module_name(selected), []).append(selected)
    own = module_name(path)
    package = own if path.endswith("/__init__.py") else own.rpartition(".")[0]
    found: set[Observation] = set()
    notices: set[Notice] = set()

    def add_import(
        module: str, node: ast.Import | ast.ImportFrom, *, inferred: bool = False
    ) -> None:
        targets = modules.get(module, [])
        if len(targets) != 1:
            code = "ambiguous_selected_module" if targets else "unselected_import"
            notices.add(Notice(code, node.lineno, module))
            return
        if inferred:
            notices.add(Notice("from_import_submodule_candidate", node.lineno, module))
        found.add(
            Observation(
                Relation(path, "IMPORTS", targets[0], "inferred" if inferred else "static"),
                node.lineno,
                node.end_lineno or node.lineno,
            )
        )

    # Include conditional/function-local imports as syntax, never as executed calls.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add_import(alias.name, node)
        elif isinstance(node, ast.ImportFrom):
            prefix = ""
            if node.level:
                parts = package.split(".") if package else []
                if node.level > len(parts):
                    notices.add(Notice("relative_import_outside_package", node.lineno, ""))
                    continue
                prefix = ".".join(parts[: len(parts) - node.level + 1])
            if node.module:
                add_import(".".join(filter(None, (prefix, node.module))), node)
            else:
                for alias in node.names:
                    if alias.name == "*":
                        notices.add(Notice("star_import_unresolved", node.lineno, prefix))
                    else:
                        add_import(
                            ".".join(filter(None, (prefix, alias.name))), node, inferred=True
                        )
            if any(alias.name == "*" for alias in node.names):
                notices.add(Notice("star_import_names_unresolved", node.lineno, node.module or ""))
        elif isinstance(node, ast.Call) and (
            isinstance(node.func, ast.Name)
            and node.func.id == "__import__"
            or isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
        ):
            notices.add(Notice("dynamic_import_unresolved", node.lineno, ""))

    class Definitions(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scopes: list[tuple[str, str]] = []

        def definition(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
            if any(kind == "function" for kind, _ in self.scopes):
                notices.add(Notice("nested_definition_unresolved", node.lineno, node.name))
                return
            owner = path + (":" + ".".join(name for _, name in self.scopes) if self.scopes else "")
            qualified = ".".join([*(name for _, name in self.scopes), node.name])
            # The definition's first line establishes its name; no body/call inference.
            found.add(
                Observation(
                    Relation(owner, "DEFINES", path + ":" + qualified), node.lineno, node.lineno
                )
            )
            self.scopes.append(
                ("class" if isinstance(node, ast.ClassDef) else "function", node.name)
            )
            self.generic_visit(node)
            self.scopes.pop()

        visit_FunctionDef = definition
        visit_AsyncFunctionDef = definition
        visit_ClassDef = definition

    try:
        Definitions().visit(tree)
    except RecursionError as error:
        raise ContractError("Python lexical nesting exceeds analysis limits") from error
    if len(found) > 2048 or len(notices) > 2048:
        raise ContractError("Python observations exceed 2048 facts or diagnostics")
    return Analysis(
        tuple(
            sorted(
                found,
                key=lambda o: (
                    o.start_line,
                    o.end_line,
                    o.relation.left,
                    o.relation.predicate,
                    o.relation.right,
                ),
            )
        ),
        tuple(sorted(notices, key=lambda n: (n.line, n.code, n.target))),
    )
