"""Explicit Python syntax facts. No import execution, alias inference or call graph."""

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from chronorag.contracts.budgets import BudgetTracker, Usage
from chronorag.contracts.identity import entity_id
from chronorag.contracts.models import Assertion, Chunk, Entity, ExtractionResult
from chronorag.contracts.temporal import Validity
from chronorag.errors import ContractError
from chronorag.ingestion.preparation import assertion_id

VERSION = "codeatlas:python-ast-3.12:v1"


@dataclass(frozen=True)
class Relation:
    left: str
    predicate: str
    right: str
    origin: str = "static"


def relations(path: str, text: str, files: set[str]) -> tuple[Relation, ...]:
    if not path.endswith(".py"):
        return ()
    try:
        tree = ast.parse(text)
    except (SyntaxError, RecursionError) as error:
        raise ContractError("selected Python source cannot be parsed") from error
    found = set()
    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = [node.module]
        for module in modules:
            target = module.replace(".", "/") + ".py"
            if target in files:
                found.add(Relation(path, "IMPORTS", target))
        # Module-level definitions only: nested names require qualified scope analysis.
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(Relation(path, "DEFINES", path + ":" + node.name))
    return tuple(sorted(found, key=lambda r: (r.left, r.predicate, r.right)))


def identity(collection: str, repository_id: str, name: str) -> str:
    return entity_id(collection, "CodeResource", repository_id + ":" + name)


class CodeExtractor:
    def __init__(self, repository_id: str, *, version: str = VERSION) -> None:
        self.repository_id = repository_id
        self.version = version
        self.facts: tuple[Relation, ...] = ()
        self.validity = Validity()

    async def extract(self, chunks: Sequence[Chunk], budget: BudgetTracker) -> ExtractionResult:
        budget.reserve(Usage())
        if len(chunks) != 1:
            raise ContractError("CodeAtlas demo documents must fit one canonical chunk")
        ref = chunks[0].source
        entities = {}
        assertions = {}
        for fact in self.facts:
            for name in (fact.left, fact.right):
                key = self.repository_id + ":" + name
                eid = identity(ref.collection, self.repository_id, name)
                entities[eid] = Entity(ref.collection, eid, "CodeResource", key, name)
            left, right = (
                identity(ref.collection, self.repository_id, n) for n in (fact.left, fact.right)
            )
            aid = assertion_id(ref, self.version, left, fact.predicate, right, self.validity)
            assertions[aid] = Assertion(
                ref.collection,
                aid,
                left,
                fact.predicate,
                right,
                (ref,),
                self.validity,
                datetime.now(UTC),
                self.version,
            )
        return ExtractionResult(tuple(entities.values()), tuple(assertions.values()))
