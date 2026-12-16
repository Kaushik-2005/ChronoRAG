"""Explicit CLI configuration. Credentials come only from the environment."""

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from chronorag.contracts.identity import validate_collection
from chronorag.errors import ContractError


@dataclass(frozen=True, slots=True)
class Settings:
    collection: str
    ledger: Path
    hydradb_uri: str | None
    token: str = field(repr=False)
    model_cache: Path = field(default_factory=lambda: Path(".dist/models").resolve())
    graph_required: bool = True
    trace_dir: Path = field(default_factory=lambda: Path(".dist/traces").resolve())
    groq_api_key: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        validate_collection(self.collection)
        if self.hydradb_uri is None:
            if self.graph_required:
                raise ContractError("a HydraDB URI is required for this strategy")
            return
        try:
            parsed = urlsplit(self.hydradb_uri)
            port = parsed.port
        except ValueError as error:
            raise ContractError("invalid HydraDB URI") from error
        if (
            parsed.scheme not in {"bolt", "bolt+s", "bolt+ssc"}
            or not parsed.hostname
            or (
                parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
                or parsed.path not in ("", "/")
                or not port
            )
        ):
            raise ContractError("use an explicit Bolt host and port without URI credentials")
        if self.graph_required and not self.token.strip():
            raise ContractError("set CHRONORAG_HYDRADB_TOKEN in the environment")


def load_settings(
    *,
    collection: str,
    ledger: str | None,
    hydradb_uri: str | None,
    config_path: str | None = None,
    environment: Mapping[str, str] | None = None,
    model_cache: str | None = None,
    require_graph: bool = True,
    trace_dir: str | None = None,
) -> Settings:
    environment = os.environ if environment is None else environment
    values: dict[str, object] = {}
    if config_path is not None:
        try:
            with Path(config_path).open("rb") as stream:
                data = tomllib.load(stream)
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise ContractError("cannot read the configuration file") from error
        if set(data) != {"chronorag"} or not isinstance(data["chronorag"], dict):
            raise ContractError("configuration must contain only a chronorag table")
        values = data["chronorag"]
        if set(values) - {"ledger", "hydradb_uri", "model_cache", "trace_dir"}:
            raise ContractError("unknown configuration key; credentials belong in the environment")
        if any(not isinstance(value, str) or not value.strip() for value in values.values()):
            raise ContractError("configuration values must be non-empty strings")
    ledger_value = (
        ledger
        if ledger is not None
        else (
            environment["CHRONORAG_LEDGER"]
            if "CHRONORAG_LEDGER" in environment
            else values.get("ledger")
        )
    )
    uri_value = (
        hydradb_uri
        if hydradb_uri is not None
        else environment["CHRONORAG_HYDRADB_URI"]
        if "CHRONORAG_HYDRADB_URI" in environment
        else values.get("hydradb_uri")
    )
    if not isinstance(ledger_value, str) or not ledger_value.strip():
        raise ContractError("set --ledger, CHRONORAG_LEDGER or the ledger configuration")
    if (uri_value is not None and (not isinstance(uri_value, str) or not uri_value.strip())) or (
        require_graph and uri_value is None
    ):
        raise ContractError("set --hydradb-uri, CHRONORAG_HYDRADB_URI or the URI configuration")
    cache_value: object = (
        model_cache if model_cache is not None else environment.get("CHRONORAG_MODEL_CACHE")
    )
    if cache_value is None:
        cache_value = values.get("model_cache", ".dist/models")
    if not isinstance(cache_value, str) or not cache_value.strip():
        raise ContractError("model_cache must be a non-empty path")
    if uri_value is not None and not isinstance(uri_value, str):
        raise ContractError("invalid HydraDB URI")
    trace_value: object = (
        trace_dir
        if trace_dir is not None
        else environment["CHRONORAG_TRACE_DIR"]
        if "CHRONORAG_TRACE_DIR" in environment
        else values.get("trace_dir", ".dist/traces")
    )
    if not isinstance(trace_value, str) or not trace_value.strip():
        raise ContractError("trace_dir must be a non-empty path")
    return Settings(
        collection,
        Path(ledger_value).resolve(),
        uri_value,
        environment.get("CHRONORAG_HYDRADB_TOKEN", ""),
        Path(cache_value).resolve(),
        require_graph,
        Path(trace_value).resolve(),
        environment.get("GROQ_API_KEY", ""),
    )
