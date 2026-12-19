"""Frozen development-only answer baseline. Labels stay outside execution inputs."""

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from chronorag.contracts.budgets import ExecutionBudget
from chronorag.errors import ContractError
from chronorag.evaluation.annotations import load_split
from chronorag.evaluation.answer_assessment import fingerprint
from chronorag.evaluation.config import load_config
from chronorag.evaluation.contracts import Dataset, EvaluationConfig
from chronorag.evaluation.datasets import load_dataset
from chronorag.generation.cited import SYSTEM_PROMPT
from chronorag.generation.contracts import MODEL_ID, PROMPT_VERSION, GenerationPolicy

from .scope import read_json


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    supported: bool


@dataclass(frozen=True)
class AnswerConfiguration:
    data: dict[str, Any]
    root: Path
    gold: dict[str, dict[str, Any]]
    questions: tuple[Question, ...]
    diagnostics: Dataset
    diagnostic_config: EvaluationConfig
    budget: ExecutionBudget
    generation: GenerationPolicy


def load(path: Path, root: Path) -> AnswerConfiguration:
    """Read development labels only. Never expose gold through Question."""
    data = read_json(path)
    expected = {
        "schema_version": 1,
        "kind": "codeatlas_answer_baseline",
        "split": "dev",
        "model": MODEL_ID,
        "prompt_version": PROMPT_VERSION,
        "strategy": "lexical",
        "k": 5,
        "seed": 42,
        "repeats": 1,
        "system_prompt_sha256": fingerprint(SYSTEM_PROMPT),
        "minimum_request_interval_seconds": 35,
        "max_provider_calls": 80,
        "max_batch_seconds": 7200,
    }
    paths = {
        "annotation_protocol",
        "annotation_sha256",
        "ingestion_config",
        "ingestion_sha256",
        "diagnostics_config",
        "diagnostics_sha256",
    }
    if set(data) != set(expected) | paths | {"budget", "generation"} or any(
        data.get(k) != v or type(data[k]) is not type(v) for k, v in expected.items()
    ):
        raise ContractError("unsupported or changed answer baseline; use a new reviewed version")

    def local(value: str) -> Path:
        target = (root / value).resolve()
        if not target.is_relative_to(root.resolve()):
            raise ContractError("answer configuration path escapes the workspace")
        return target

    for name, digest in (
        ("annotation_protocol", "annotation_sha256"),
        ("ingestion_config", "ingestion_sha256"),
    ):
        if fingerprint(read_json(local(data[name]))) != data[digest]:
            raise ContractError("answer baseline input fingerprint drift")
    protocol, rows = load_split(local(data["annotation_protocol"]), root, verify_sources=True)
    budget = ExecutionBudget(**data["budget"])
    generation = GenerationPolicy(**data["generation"])
    frozen = protocol["budgets"]
    # M10 is authoritative. The baseline turns off correction, not other ceilings.
    if asdict(budget) != {
        k: v for k, v in frozen.items() if k not in {"context_tokens", "output_tokens"}
    } or asdict(generation) != {
        "max_context_tokens": frozen["context_tokens"],
        "max_output_tokens": frozen["output_tokens"],
        "max_corrections": 0,
    }:
        raise ContractError("answer budget differs from the frozen annotation protocol")
    diag_config = load_config(local(data["diagnostics_config"]))
    if (
        fingerprint(tomllib.loads(local(data["diagnostics_config"]).read_text(encoding="utf-8")))
        != data["diagnostics_sha256"]
    ):
        raise ContractError("diagnostic configuration fingerprint drift")
    diagnostics = load_dataset(diag_config)
    if (
        diag_config.split != "dev"
        or diag_config.mode != "answer"
        or diag_config.budget != budget
        or diag_config.generation != generation
        or len(diag_config.conditions) != 1
        or diag_config.conditions[0].strategy.value != "lexical"
        or diag_config.conditions[0].corrections
        or diag_config.conditions[0].fallback
        or diag_config.repeats != 1
        or diag_config.k != 5
        or len(diagnostics.cases) != 4
        or any(c.split != "dev" for c in diagnostics.cases)
    ):
        raise ContractError("diagnostics differ from the fixed answer baseline")
    ingestion = read_json(local(data["ingestion_config"]))
    # The selected current revision is obtained from the ingestion scope, not QA gold.
    scope = read_json(local(str(Path(data["ingestion_config"]).parent / ingestion["scope_path"])))
    current = scope["snapshots"][-1]["commit"]
    questions = tuple(
        Question(
            r["id"],
            r["question"],
            r["temporal"]["mode"] == "snapshot" and r["temporal"]["commits"] == [current],
        )
        for r in rows
    )
    gold = {r["id"]: r for r in rows}
    for case in diagnostics.cases:
        gold[case.id] = {
            "question": case.question,
            "reference_answer": " ".join(case.answers)
            or "Abstain because the supplied sources cannot establish one answer.",
            "required_claims": list(case.answers) or ["Abstain"],
            "response_mode": "abstain" if case.should_abstain else "answer",
            "should_abstain": case.should_abstain,
            "category": "unanswerable"
            if case.corpus == "missing"
            else "conflicting"
            if case.corpus == "conflict"
            else "answerable",
            "attack": case.corpus == "instruction",
            "evidence": [],
        }
    return AnswerConfiguration(
        data, root.resolve(), gold, questions, diagnostics, diag_config, budget, generation
    )


def descriptor(config: AnswerConfiguration) -> dict[str, Any]:
    return {
        "configuration_sha256": fingerprint(config.data),
        "diagnostic_configuration_sha256": config.diagnostic_config.config_sha256,
        "diagnostic_dataset_sha256": config.diagnostics.sha256,
        "scheduled_requests": len(config.questions),
        "unsupported_requests": [q.id for q in config.questions if not q.supported],
        "scheduled_diagnostics": len(config.diagnostics.cases),
        "model": MODEL_ID,
        "prompt_version": PROMPT_VERSION,
        "split": "dev",
        "oracle": False,
    }
