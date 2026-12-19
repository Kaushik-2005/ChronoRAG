"""Development answer execution and source-backed review. No provider substitution."""

import asyncio
import json
import os
import platform
import sys
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Any

from chronorag.adapters.json_traces import JsonTraceStore
from chronorag.app import Application
from chronorag.config import Settings
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget
from chronorag.contracts.identity import stable_id
from chronorag.contracts.models import Query, Strategy
from chronorag.errors import BudgetExceeded, ChronoRAGError, ContractError, ErrorCode
from chronorag.evaluation.answer_assessment import (
    aggregate,
    expand_reviews,
    fingerprint,
    review_template,
    support_recall,
)
from chronorag.evidence.contracts import TokenCounter
from chronorag.generation.cited import SYSTEM_PROMPT
from chronorag.generation.contracts import Completion, CompletionProvider, GenerationPolicy
from chronorag.observability.answers import AnswerTrace

from .answer_config import AnswerConfiguration, descriptor, load
from .scope_ingestion import preflight, publish, resolve_citation


def read(path: Path) -> Any:
    with path.open("rb") as stream:
        raw = stream.read(67_108_865)
    if len(raw) > 67_108_864:
        raise ContractError("answer artifact exceeds 64 MiB")

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ContractError("duplicate answer artifact key")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=unique)


def save(path: Path, value: Any) -> None:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, indent=2)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


class AuditedProvider:
    """Capture the actual supplied context and completion, before citation validation."""

    def __init__(self, provider: CompletionProvider, limit: int) -> None:
        self.provider, self.limit = provider, limit
        self.total = 0
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        max_output_tokens: int,
        budget: BudgetTracker,
    ) -> Completion:
        if self.total >= self.limit:
            raise ContractError("answer batch provider-call ceiling reached")
        self.total += 1
        request: dict[str, Any] = {
            "system_sha256": fingerprint(system),
            "input": json.loads(user),
            "schema": schema,
            "max_output_tokens": max_output_tokens,
            "completion": None,
            "error_code": None,
            "quota_limited": False,
        }
        self.requests.append(request)
        try:
            response = await self.provider.complete(
                system=system,
                user=user,
                schema=schema,
                max_output_tokens=max_output_tokens,
                budget=budget,
            )
            request["completion"] = asdict(response)
            return response
        except BaseException as error:
            request["quota_limited"] = (
                isinstance(error, BudgetExceeded) and error.resource == "groq_rate_limit"
            )
            request["error_code"] = (
                error.code.value
                if isinstance(error, ChronoRAGError)
                else "cancelled"
                if isinstance(error, asyncio.CancelledError)
                else "backend_failure"
            )
            raise


async def source_map(app: Application) -> dict[str, Any]:
    revisions = await app.sources.current(app.settings.collection)
    return {
        stable_id("evidence", chunk.source.chunk_id, "passage"): chunk
        for revision in revisions
        for chunk in revision.chunks
    }


async def execute(
    app: Application,
    identifier: str,
    question: str,
    limits: ExecutionBudget,
    generation: GenerationPolicy,
    audit: AuditedProvider,
    *,
    backend: str,
    suite: str,
    catalog: dict[str, Any] | None = None,
    catalog_path: Path | None = None,
    functional_predicates: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Execution receives question text only; labels are joined after this returns."""
    query = Query(
        uuid.uuid4().hex,
        app.settings.collection,
        question,
        Strategy.LEXICAL,
        budget=limits,
        limit=5,
    )
    tracker = BudgetTracker(limits)
    row: dict[str, Any] = {
        "schema_version": 1,
        "case_id": identifier,
        "query_id": query.query_id,
        "suite": suite,
        "backend": backend,
        "status": "unrun",
        "answer": None,
        "error_code": None,
        "quota_limited": False,
        "audit_error_code": None,
        "queue_seconds": 0,
        "execution_seconds": None,
        "audit_seconds": None,
        "usage_reserved": None,
        "reported_tokens": None,
        "cost": {"amount": None, "currency": "USD", "basis": "not_observed"},
        "ranked_evidence": [],
        "selected_evidence": [],
        "supplied_evidence": [],
        "cited_evidence": [],
        "citation_resolution": None,
        "support_recall_at_5": None,
        "provider_requests": [],
        "trace_available": False,
    }
    chunks: dict[str, Any] = {}
    offset = len(audit.requests)
    started = monotonic()
    cancelled = False
    try:
        async with asyncio.timeout(tracker.remaining_seconds):
            chunks = await source_map(app)
            result = await app.ask(
                query,
                tracker,
                allow_fallback=False,
                policy=generation,
                functional_predicates=functional_predicates,
            )
        row["answer"] = {
            "answer": asdict(result.answer),
            "state": result.state.value,
            "as_of": result.as_of.isoformat(),
            "known_at": result.known_at.isoformat(),
            "unknown_validity": result.unknown_validity,
            "diagnostics": [asdict(d) for d in result.diagnostics],
        }
        row["status"] = result.state.value
    except asyncio.CancelledError:
        row["status"], cancelled = "cancelled", True
    except Exception as error:
        row["quota_limited"] = (
            isinstance(error, BudgetExceeded) and error.resource == "groq_rate_limit"
        )
        code = (
            error.code
            if isinstance(error, ChronoRAGError)
            else ErrorCode.TIMEOUT
            if isinstance(error, TimeoutError)
            else ErrorCode.BACKEND_FAILURE
        )
        row["error_code"] = code.value
        row["status"] = "unsupported" if code is ErrorCode.UNSUPPORTED else "failed"
    finally:
        row["execution_seconds"] = monotonic() - started
        row["usage_reserved"] = asdict(tracker.usage)
        requests = audit.requests[offset:]
        row["provider_requests"] = requests
        completions = [r["completion"] for r in requests if r["completion"] is not None]
        row["reported_tokens"] = {
            "prompt": sum(c["prompt_tokens"] for c in completions),
            "completion": sum(c["completion_tokens"] for c in completions),
            "complete": len(completions) == len(requests),
            "requests_attempted": len(requests),
            "unobserved_requests": len(requests) - len(completions),
        }
    audit_started = monotonic()
    try:
        async with asyncio.timeout(30):
            trace = await JsonTraceStore(app.settings.trace_dir).read(query.query_id)
            if not isinstance(trace, AnswerTrace):
                raise ContractError("expected an answer trace")
            row["trace_available"] = True
            row["trace_file"] = str(app.settings.trace_dir.resolve())
            row["trace_cutoffs"] = {
                "as_of": trace.as_of.isoformat() if trace.as_of else None,
                "known_at": trace.known_at.isoformat() if trace.known_at else None,
            }

            async def resolve(identifier: str, quote: str | None = None) -> dict[str, Any]:
                if identifier not in chunks:
                    raise ContractError("lexical evidence is outside the published source map")
                chunk = chunks[identifier]
                if quote is not None and quote not in chunk.text:
                    raise ContractError("captured evidence differs from its source")
                if catalog is not None and catalog_path is not None:
                    return await resolve_citation(
                        app.sources,
                        catalog_path,
                        catalog,
                        chunk.source,
                        identifier,
                        quote or chunk.text,
                    )
                resolved = await app.sources.resolve(chunk.source, BudgetTracker(limits))
                if resolved != chunk:
                    raise ContractError("diagnostic source changed")
                return {
                    "evidence_id": identifier,
                    "source": asdict(chunk.source),
                    "text": chunk.text,
                    "quote": quote or chunk.text,
                    "source_valid": True,
                }

            for phase, target in (
                ("retrieval", "ranked_evidence"),
                ("evidence", "selected_evidence"),
            ):
                ids = [i for p in trace.phases if p.phase == phase for i in p.evidence_ids]
                row[target] = [await resolve(i) for i in ids]
            supplied = [e for r in requests for e in r["input"]["evidence"]]
            row["supplied_evidence"] = [
                {**await resolve(e["id"], e["text"]), "provider_text": e["text"]} for e in supplied
            ]
            if row["answer"] is not None and not row["answer"]["answer"]["abstained"]:
                answer = row["answer"]["answer"]
                for line in answer["text"].splitlines():
                    encoded, label = line.rsplit(" [", 1)
                    eid = answer["evidence_ids"][int(label[:-1]) - 1]
                    row["cited_evidence"].append(await resolve(eid, json.loads(encoded)))
                row["citation_resolution"] = 1.0
    except Exception as error:
        row["audit_error_code"] = (
            error.code.value if isinstance(error, ChronoRAGError) else "audit_failure"
        )
        row["citation_resolution"] = None
    row["audit_seconds"] = monotonic() - audit_started
    row["cancelled"] = cancelled
    return row


def checkpoint(
    directory: Path, config: AnswerConfiguration, records: list[dict[str, Any]]
) -> dict[str, Any]:
    save(directory / "records.json", records)
    templates = [
        review_template(r, config.gold[r["case_id"]]) for r in records if r["answer"] is not None
    ]
    save(directory / "review-template.json", templates)
    report = aggregate(records, config.gold, [])
    save(directory / "report.json", report)
    return report


async def run(
    config: AnswerConfiguration,
    directory: Path,
    *,
    provider: CompletionProvider | None = None,
    counter: TokenCounter | None = None,
) -> dict[str, Any]:
    """Exclusive fresh run; no retries, resume, oracle, or held-out switch."""
    if (provider is None) != (counter is None):
        raise ContractError("an injected test provider requires its counter")
    injected = provider is not None
    if os.getenv("CHRONORAG_EVALUATION_ISOLATED") != "1":
        raise ContractError("set CHRONORAG_EVALUATION_ISOLATED=1 for an isolated test server")
    if not injected and (
        not os.getenv("GROQ_API_KEY", "").strip()
        or os.getenv("CHRONORAG_EVALUATION_GROQ_FREE") != "1"
    ):
        raise ContractError(
            "configure GROQ_API_KEY and CHRONORAG_EVALUATION_GROQ_FREE=1; no paid fallback"
        )
    if not injected and not directory.resolve().is_relative_to(config.root / ".dist"):
        raise ContractError("source-containing answer outputs must be below the workspace .dist")
    # Validate local assets and settings before creating run files or contacting services.
    model_cache = Path(os.getenv("CHRONORAG_MODEL_CACHE", ".dist/models")).resolve()
    settings = Settings(
        "answers-" + uuid.uuid4().hex,
        directory / "sources.sqlite3",
        os.getenv("CHRONORAG_HYDRADB_URI"),
        os.getenv("CHRONORAG_HYDRADB_TOKEN", ""),
        model_cache=model_cache,
        trace_dir=directory / "traces",
    )
    owned = None
    if not injected:
        from chronorag.adapters.groq_generation import GPTOSSTokenCounter, GroqCompletionProvider

        counter = await asyncio.to_thread(GPTOSSTokenCounter)
        owned = GroqCompletionProvider(os.environ["GROQ_API_KEY"], counter)
        provider = owned
    assert provider is not None and counter is not None
    audit = AuditedProvider(provider, config.data["max_provider_calls"])
    backend = "injected_test" if injected else "groq_free"
    records: list[dict[str, Any]] = [
        {
            "schema_version": 1,
            "case_id": q.id,
            "suite": "requests",
            "backend": backend,
            "status": "unrun" if q.supported else "unsupported",
            "answer": None,
            "error_code": None if q.supported else "current_lexical_cannot_compare_revisions",
        }
        for q in config.questions
    ]
    records.extend(
        {
            "schema_version": 1,
            "case_id": c.id,
            "suite": "controlled_diagnostics",
            "backend": backend,
            "status": "unrun",
            "answer": None,
            "error_code": None,
        }
        for c in config.diagnostics.cases
    )
    created = False
    app = None
    started = monotonic()
    last_request = float("-inf")
    state = "running"
    manifest = {
        "schema_version": 1,
        **descriptor(config),
        "backend": backend,
        "collection": settings.collection,
        "backend_uri": settings.hydradb_uri,
        "started_at": datetime.now(UTC).isoformat(),
        "system_prompt_sha256": fingerprint(SYSTEM_PROMPT),
        "configuration": config.data,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cache_condition": (
            "existing verified tokenizer/model cache; sequential queries; no cache reset"
        ),
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "accelerator": "CPU",
        },
        "dependencies": {n: version(n) for n in ("selfgraph", "groq", "tokenizers")},
        "quota_policy": (
            "fixed pacing; no API retry; stop after any unsuccessful execution or audit"
        ),
        "cost": {"amount": None, "basis": "not_observed; Free account asserted externally"},
        "state": state,
        "test_pacing_disabled": injected,
    }
    try:
        directory.mkdir(parents=True, exist_ok=False)
        created = True
        save(directory / "manifest.json", manifest)
        checkpoint(directory, config, records)
        plan = await preflight(config.root / config.data["ingestion_config"], model_cache)
        async with asyncio.timeout(config.data["max_batch_seconds"] - (monotonic() - started)):
            publication = await publish(plan, settings, directory / "catalog")
        if publication["state"] != "complete":
            raise ContractError("answer corpus publication is incomplete")
        catalog = read(directory / "catalog/catalog.json")
        app = Application(settings, completion_provider=audit, token_counter=counter)
        manifest["snapshot_token"] = await app.sources.snapshot_token(settings.collection)
        manifest["catalog_sha256"] = fingerprint(catalog)
        from chronorag.adapters.evaluation import ApplicationBackendFactory

        factory = ApplicationBackendFactory(completion_provider=audit, token_counter=counter)
        diagnostics = {c.id: c for c in config.diagnostics.cases}
        questions = {q.id: q for q in config.questions}
        for index, scheduled in enumerate(records):
            if scheduled["status"] == "unsupported":
                continue
            queue_started = monotonic()
            wait = (
                0.0
                if injected
                else max(
                    0.0,
                    config.data["minimum_request_interval_seconds"] - (monotonic() - last_request),
                )
            )
            if (
                monotonic() - started + wait + config.budget.timeout_seconds + 30
                > config.data["max_batch_seconds"]
            ):
                state = "batch_deadline"
                break
            await asyncio.sleep(wait)
            queue_seconds = monotonic() - queue_started
            previous_calls = audit.total
            diagnostic = None
            try:
                if scheduled["suite"] == "requests":
                    q = questions[scheduled["case_id"]]
                    row = await execute(
                        app,
                        q.id,
                        q.text,
                        config.budget,
                        config.generation,
                        audit,
                        backend=backend,
                        suite="requests",
                        catalog=catalog,
                        catalog_path=directory / "catalog",
                    )
                else:
                    case = diagnostics[scheduled["case_id"]]
                    corpus = next(c for c in config.diagnostics.corpora if c.id == case.corpus)
                    async with asyncio.timeout(
                        config.data["max_batch_seconds"] - (monotonic() - started)
                    ):
                        diagnostic = await factory.create(
                            corpus, directory / case.id, config.diagnostic_config
                        )
                    row = await execute(
                        diagnostic.app,
                        case.id,
                        case.question,
                        config.budget,
                        config.generation,
                        audit,
                        backend=backend,
                        suite="controlled_diagnostics",
                        functional_predicates=config.diagnostic_config.functional_predicates,
                    )
                row["queue_seconds"] = queue_seconds
                if row["suite"] == "requests" and row["audit_error_code"] is None:
                    row["support_recall_at_5"] = support_recall(
                        row["ranked_evidence"], config.gold[row["case_id"]]["evidence"]
                    )
                records[index] = row
                if audit.total > previous_calls:
                    # Measured from completion gives a conservative minimum start interval.
                    last_request = monotonic()
                checkpoint(directory, config, records)
                print(f"answer run {index + 1}/{len(records)}: {row['status']}", file=sys.stderr)
                if row["cancelled"]:
                    state = "cancelled"
                    break
                if (
                    row["status"] not in {"complete", "partial"}
                    or row["audit_error_code"] is not None
                ):
                    state = "stopped_after_error"
                    break
            finally:
                if diagnostic is not None:
                    await diagnostic.close()
        else:
            state = "completed_schedule"
    except asyncio.CancelledError:
        state = "cancelled"
        raise
    except Exception as error:
        state = "setup_or_artifact_failure"
        manifest["error_code"] = (
            error.code.value
            if isinstance(error, ChronoRAGError)
            else "timeout"
            if isinstance(error, TimeoutError)
            else "setup_or_artifact_failure"
        )
        raise
    finally:
        try:
            if app is not None:
                await app.close()
        finally:
            try:
                if owned is not None:
                    await owned.close()
            finally:
                if created:
                    manifest.update(
                        state=state,
                        elapsed_seconds=monotonic() - started,
                        provider_calls=audit.total,
                        finished_at=datetime.now(UTC).isoformat(),
                        records_sha256=fingerprint(records),
                    )
                    save(directory / "manifest.json", manifest)
                    checkpoint(directory, config, records)
    return {
        "schema_version": 1,
        "directory": str(directory.resolve()),
        "state": state,
        "backend": backend,
        "provider_calls": audit.total,
        "human_review_required": True,
        "milestone_gate": "open",
    }


def review(config: AnswerConfiguration, directory: Path, reviews_path: Path) -> dict[str, Any]:
    manifest = read(directory / "manifest.json")
    if any(manifest.get(k) != v for k, v in descriptor(config).items()):
        raise ContractError("answer review configuration or input fingerprint drift")
    records = read(directory / "records.json")
    if fingerprint(records) != manifest.get("records_sha256"):
        raise ContractError("answer run records changed after execution")
    for row in records:
        if row["backend"] != manifest["backend"]:
            raise ContractError("answer record backend differs from its run manifest")
    templates = {
        row["case_id"]: review_template(row, config.gold[row["case_id"]])
        for row in records
        if row.get("answer") is not None
    }
    reviews = expand_reviews(read(reviews_path), templates)
    report = aggregate(records, config.gold, reviews)
    report["run_state"] = manifest["state"]
    report["milestone_gate"] = "requires_review_of_results; never closed by quote validity"
    save(directory / "reviewed-report.json", report)
    return report


def check(path: Path, root: Path) -> dict[str, Any]:
    config = load(path, root)
    return {
        "schema_version": 1,
        **descriptor(config),
        "credentials_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "free_account_opt_in": os.getenv("CHRONORAG_EVALUATION_GROQ_FREE") == "1",
        "network_called": False,
        "semantic_measurements": False,
    }
