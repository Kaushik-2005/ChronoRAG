"""Strict, local-only evaluation configuration. Paths are relative to the TOML file."""

import hashlib
import tomllib
from pathlib import Path

from chronorag.contracts.budgets import ExecutionBudget
from chronorag.contracts.models import Strategy
from chronorag.errors import ContractError
from chronorag.evaluation.contracts import Condition, EvaluationConfig
from chronorag.generation.contracts import GenerationPolicy


def load_config(path: Path) -> EvaluationConfig:
    try:
        raw = path.read_bytes()
        if len(raw) > 65536:
            raise ContractError("evaluation configuration exceeds 64 KiB")
        data = tomllib.loads(raw.decode("utf-8"))
        allowed = {
            "dataset",
            "output",
            "split",
            "mode",
            "seed",
            "repeats",
            "k",
            "max_seconds",
            "conditions",
            "budget",
            "generation",
            "functional_predicates",
        }
        if set(data) - allowed:
            raise ContractError("unknown evaluation configuration key")
        dataset = data["dataset"]
        if set(dataset) - {"path", "sha256", "format", "version", "variant", "case_ids"}:
            raise ContractError("unknown dataset configuration key")
        conditions = tuple(
            Condition(
                strategy=Strategy(c["strategy"]), **{k: v for k, v in c.items() if k != "strategy"}
            )
            for c in data["conditions"]
        )
        base = path.resolve().parent
        config = EvaluationConfig(
            config_sha256=hashlib.sha256(raw).hexdigest(),
            dataset_path=(base / dataset["path"]).resolve(),
            dataset_sha256=dataset["sha256"],
            dataset_format=dataset.get("format", "chronorag"),
            dataset_version=dataset.get("version", "1"),
            dataset_variant=dataset.get("variant", ""),
            case_ids=tuple(dataset.get("case_ids", [])),
            output=(base / data["output"]).resolve(),
            split=data.get("split", "dev"),
            mode=data.get("mode", "retrieval"),
            seed=data.get("seed", 42),
            repeats=data.get("repeats", 1),
            k=data.get("k", 5),
            max_seconds=data.get("max_seconds", 600),
            conditions=conditions,
            budget=ExecutionBudget(**data.get("budget", {"max_tokens": 10000})),
            generation=GenerationPolicy(**data.get("generation", {})),
            functional_predicates=tuple(data.get("functional_predicates", [])),
        )
        if len(config.case_ids) > 100 or any(not isinstance(x, str) for x in config.case_ids):
            raise ContractError("invalid case selection")
        return config
    except ContractError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise ContractError("invalid evaluation configuration") from error
