"""Original revision and publication ledger; no graph or vector search engine.

Use one ingestion coordinator per ledger and graph namespace. Each SQLite operation
commits separately. SQLite transactions do not make a graph write atomic.
"""

import asyncio
import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from chronorag.contracts.budgets import BudgetTracker, Usage
from chronorag.contracts.identity import revision_id, source_id, validate_collection
from chronorag.contracts.models import (
    Chunk,
    Diagnostic,
    IngestionReceipt,
    SourceDocument,
    SourceRef,
    SourceRevision,
    StoreWrite,
    WriteState,
)
from chronorag.contracts.temporal import parse_timestamp, timestamp
from chronorag.errors import BudgetExceeded, ChronoRAGError, ErrorCode
from chronorag.ingestion.preparation import NORMALIZATION_VERSION
from chronorag.ingestion.records import PreparedRevision, decode_prepared, encode_prepared
from chronorag.retrieval.contracts import PublishedRevision, SourceSnapshot

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
 collection TEXT NOT NULL, id TEXT PRIMARY KEY, published TEXT, desired TEXT,
 deleted INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS revisions (
 id TEXT PRIMARY KEY, source TEXT NOT NULL, locator TEXT NOT NULL,
 upstream TEXT NOT NULL, media_type TEXT NOT NULL, original BLOB NOT NULL,
 recorded_at TEXT NOT NULL, prepared TEXT, receipt TEXT);
CREATE TABLE IF NOT EXISTS chunks (
 id TEXT PRIMARY KEY, revision TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS publication_events (
 sequence INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL,
 revision TEXT, recorded_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS deletion_writes (
 source TEXT PRIMARY KEY, state TEXT NOT NULL, code TEXT);
"""


class SQLiteSources:
    def __init__(self, path: Path, *, clock: Callable[[], datetime] | None = None) -> None:
        self.path = path.resolve()
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = asyncio.Lock()

    async def _run[T](self, operation: Callable[[sqlite3.Connection], T]) -> T:
        def run() -> T:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, timeout=5)
            connection.row_factory = sqlite3.Row
            try:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version not in (0, 1):
                    raise ChronoRAGError(ErrorCode.UNSUPPORTED, "unsupported source ledger version")
                connection.executescript(SCHEMA)
                connection.execute("PRAGMA user_version=1")
                with connection:
                    return operation(connection)
            finally:
                connection.close()

        async with self._lock:
            task = asyncio.create_task(asyncio.to_thread(run))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                # A thread cannot be cancelled. Drain its finite transaction before
                # releasing the lock or reporting cancellation to the caller.
                try:
                    await task
                finally:
                    raise
            except sqlite3.Error as error:
                raise ChronoRAGError(
                    ErrorCode.BACKEND_FAILURE, "source ledger operation failed"
                ) from error

    async def retain(self, document: SourceDocument, budget: BudgetTracker) -> SourceRevision:
        budget.reserve(Usage())
        sid = source_id(document.collection, document.locator)
        rid = revision_id(sid, document.upstream_revision, document.original)

        def retain(connection: sqlite3.Connection) -> SourceRevision:
            connection.execute(
                "INSERT OR IGNORE INTO sources(collection,id) VALUES (?,?)",
                (document.collection, sid),
            )
            connection.execute(
                "INSERT OR IGNORE INTO revisions"
                "(id,source,locator,upstream,media_type,original,recorded_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    rid,
                    sid,
                    document.locator,
                    document.upstream_revision,
                    document.media_type,
                    document.original,
                    timestamp(self._clock()),
                ),
            )
            row = connection.execute("SELECT * FROM revisions WHERE id=?", (rid,)).fetchone()
            if row["original"] != document.original or row["media_type"] != document.media_type:
                raise ChronoRAGError(ErrorCode.CONFLICT, "revision identity has different content")
            return SourceRevision(
                document.collection,
                sid,
                rid,
                f"{self.path.as_uri()}#{rid}",
                document.upstream_revision,
                parse_timestamp(row["recorded_at"]),
                NORMALIZATION_VERSION,
            )

        return await self._run(retain)

    async def prepared(self, revision: str) -> PreparedRevision | None:
        def read(connection: sqlite3.Connection) -> PreparedRevision | None:
            row = connection.execute(
                "SELECT prepared FROM revisions WHERE id=?", (revision,)
            ).fetchone()
            return decode_prepared(row[0]) if row and row[0] else None

        return await self._run(read)

    async def stage(self, prepared: PreparedRevision, receipt: IngestionReceipt) -> None:
        payload = encode_prepared(prepared)

        def stage(connection: sqlite3.Connection) -> None:
            source_count = connection.execute(
                "SELECT count(*) FROM sources WHERE collection=? AND published IS NOT NULL "
                "AND deleted=0",
                (prepared.revision.collection,),
            ).fetchone()[0]
            source_row = connection.execute(
                "SELECT published,deleted FROM sources WHERE id=?", (prepared.revision.source_id,)
            ).fetchone()
            if source_count >= 100 and (not source_row[0] or source_row[1]):
                raise ChronoRAGError(ErrorCode.UNSUPPORTED, "collection exceeds 100 active sources")
            row = connection.execute(
                "SELECT prepared FROM revisions WHERE id=?", (prepared.revision.revision_id,)
            ).fetchone()
            if row is None:
                raise ChronoRAGError(ErrorCode.NOT_FOUND, "revision was not retained")
            if row[0] is not None and row[0] != payload:
                raise ChronoRAGError(ErrorCode.CONFLICT, "prepared revision is immutable")
            connection.execute(
                "UPDATE revisions SET prepared=? WHERE id=?",
                (payload, prepared.revision.revision_id),
            )
            connection.executemany(
                "INSERT OR IGNORE INTO chunks(id,revision) VALUES (?,?)",
                [(c.source.chunk_id, c.source.revision_id) for c in prepared.chunks],
            )
            connection.execute(
                "UPDATE sources SET desired=? WHERE id=?",
                (prepared.revision.revision_id, prepared.revision.source_id),
            )
            self._write_receipt(connection, receipt)

        await self._run(stage)

    @staticmethod
    def _write_receipt(connection: sqlite3.Connection, receipt: IngestionReceipt) -> None:
        payload = json.dumps(
            [
                {
                    "store": w.store,
                    "state": w.state.value,
                    "code": w.diagnostic.code.value if w.diagnostic else None,
                    "retryable": w.diagnostic.retryable if w.diagnostic else False,
                }
                for w in receipt.writes
            ]
        )
        connection.execute(
            "UPDATE revisions SET receipt=? WHERE id=?", (payload, receipt.revision.revision_id)
        )

    async def record(self, receipt: IngestionReceipt, *, publish: bool = False) -> None:
        def write(connection: sqlite3.Connection) -> None:
            self._write_receipt(connection, receipt)
            if publish:
                if not receipt.ready_to_publish:
                    raise ChronoRAGError(
                        ErrorCode.PARTIAL_WRITE, "incomplete revision cannot publish"
                    )
                row = connection.execute(
                    "SELECT desired,published,deleted FROM sources WHERE id=?",
                    (receipt.revision.source_id,),
                ).fetchone()
                if row[0] != receipt.revision.revision_id:
                    raise ChronoRAGError(ErrorCode.CONFLICT, "a newer ingestion intent exists")
                if row[1] != row[0] or row[2]:
                    connection.execute(
                        "INSERT INTO publication_events(source,revision,recorded_at) "
                        "VALUES (?,?,?)",
                        (receipt.revision.source_id, row[0], timestamp(self._clock())),
                    )
                connection.execute(
                    "UPDATE sources SET published=desired,deleted=0 WHERE id=?",
                    (receipt.revision.source_id,),
                )

        await self._run(write)

    async def receipt(self, revision: str) -> IngestionReceipt | None:
        prepared = await self.prepared(revision)
        if prepared is None:
            return None

        def read(connection: sqlite3.Connection) -> IngestionReceipt | None:
            row = connection.execute(
                "SELECT receipt FROM revisions WHERE id=?", (revision,)
            ).fetchone()
            if not row or not row[0]:
                return None
            writes = tuple(
                StoreWrite(
                    item["store"],
                    WriteState(item["state"]),
                    Diagnostic(ErrorCode(item["code"]), item["store"], item["retryable"])
                    if item["code"]
                    else None,
                )
                for item in json.loads(row[0])
            )
            return IngestionReceipt(prepared.revision, frozenset(w.store for w in writes), writes)

        return await self._run(read)

    async def current(self, collection: str) -> tuple[PreparedRevision, ...]:
        def read(connection: sqlite3.Connection) -> tuple[PreparedRevision, ...]:
            rows = connection.execute(
                "SELECT r.prepared FROM sources s JOIN revisions r ON s.published=r.id "
                "WHERE s.collection=? AND s.deleted=0 ORDER BY s.id",
                (collection,),
            ).fetchall()
            return tuple(decode_prepared(row[0]) for row in rows)

        return await self._run(read)

    @staticmethod
    def _snapshot_state(connection: sqlite3.Connection, collection: str) -> tuple[str, bool]:
        rows = connection.execute(
            "SELECT s.id,s.published,s.desired,s.deleted,r.receipt,d.state "
            "FROM sources s LEFT JOIN revisions r ON r.id=s.desired "
            "LEFT JOIN deletion_writes d ON d.source=s.id "
            "WHERE s.collection=? ORDER BY s.id",
            (collection,),
        ).fetchall()
        sequence = connection.execute(
            "SELECT COALESCE(MAX(e.sequence),0) FROM publication_events e "
            "JOIN sources s ON s.id=e.source WHERE s.collection=?",
            (collection,),
        ).fetchone()[0]
        uncertain = False
        for row in rows:
            if row[3]:
                uncertain |= row[5] != WriteState.COMPLETE.value
            elif row[2] is not None:
                uncertain |= row[1] != row[2] or not row[4]
                if row[4]:
                    uncertain |= any(w["state"] != "complete" for w in json.loads(row[4]))
        payload = json.dumps([sequence, [tuple(row) for row in rows]], separators=(",", ":"))
        return sha256(payload.encode()).hexdigest(), uncertain

    async def snapshot_token(self, collection: str) -> str:
        validate_collection(collection)
        return await self._run(lambda connection: self._snapshot_state(connection, collection)[0])

    async def snapshot(
        self, collection: str, *, known_at: datetime, history: bool = False
    ) -> SourceSnapshot:
        """Read bounded published provenance in one SQLite read transaction.

        Historical graph reads may resolve any revision published by known_at.
        The graph's effective-time selection and canonical assertion filters decide
        which facts apply. Current passage reads use only the latest publication.
        """
        validate_collection(collection)
        cutoff = timestamp(known_at)

        def read(connection: sqlite3.Connection) -> SourceSnapshot:
            connection.execute("BEGIN")
            token, uncertain = self._snapshot_state(connection, collection)
            if history:
                selection = (
                    "SELECT e.revision,MIN(e.recorded_at) AS published_at "
                    "FROM publication_events e JOIN sources s ON s.id=e.source "
                    "WHERE s.collection=? AND e.recorded_at<=? AND e.revision IS NOT NULL "
                    "GROUP BY e.revision"
                )
            else:
                selection = (
                    "SELECT e.revision,e.recorded_at AS published_at "
                    "FROM publication_events e JOIN sources s ON s.id=e.source "
                    "WHERE s.collection=? AND e.recorded_at<=? AND e.revision IS NOT NULL "
                    "AND e.sequence=(SELECT MAX(p.sequence) FROM publication_events p "
                    "WHERE p.source=e.source AND p.recorded_at<=?)"
                )
            parameters = (collection, cutoff) if history else (collection, cutoff, cutoff)
            count, size = connection.execute(
                "SELECT count(*),COALESCE(sum(length(r.prepared)),0) FROM ("
                + selection
                + ") p JOIN revisions r ON r.id=p.revision",
                parameters,
            ).fetchone()
            if count > 100 or size > 20 * 1_048_576:
                raise BudgetExceeded("source_snapshot")
            rows = connection.execute(
                "SELECT r.prepared,p.published_at FROM (" + selection + ") p "
                "JOIN revisions r ON r.id=p.revision ORDER BY r.id",
                parameters,
            ).fetchall()
            revisions = tuple(
                PublishedRevision(decode_prepared(row[0]), parse_timestamp(row[1])) for row in rows
            )
            if sum(len(r.prepared.chunks) for r in revisions) > 5000:
                raise BudgetExceeded("snapshot_chunks")
            return SourceSnapshot(revisions, token, uncertain)

        return await self._run(read)

    async def tombstone(self, collection: str, source: str) -> None:
        def write(connection: sqlite3.Connection) -> None:
            row = connection.execute(
                "SELECT deleted FROM sources WHERE collection=? AND id=?", (collection, source)
            ).fetchone()
            if row is None:
                raise ChronoRAGError(ErrorCode.NOT_FOUND, "source was not retained")
            if not row[0]:
                connection.execute(
                    "UPDATE sources SET deleted=1,desired=NULL WHERE id=?", (source,)
                )
                connection.execute(
                    "INSERT INTO publication_events(source,revision,recorded_at) VALUES (?,NULL,?)",
                    (source, timestamp(self._clock())),
                )
            connection.execute(
                "INSERT INTO deletion_writes(source,state,code) VALUES (?,?,?) "
                "ON CONFLICT(source) DO UPDATE SET state=excluded.state,code=excluded.code",
                (source, WriteState.UNKNOWN.value, ErrorCode.PARTIAL_WRITE.value),
            )

        await self._run(write)

    async def record_deletion(self, source: str, write: StoreWrite) -> None:
        await self._run(
            lambda connection: connection.execute(
                "UPDATE deletion_writes SET state=?,code=? WHERE source=?",
                (
                    write.state.value,
                    write.diagnostic.code.value if write.diagnostic else None,
                    source,
                ),
            )
            and None
        )

    async def deletion_write(self, source: str) -> StoreWrite | None:
        def read(connection: sqlite3.Connection) -> StoreWrite | None:
            row = connection.execute(
                "SELECT state,code FROM deletion_writes WHERE source=?", (source,)
            ).fetchone()
            if row is None:
                return None
            return StoreWrite(
                "graph",
                WriteState(row[0]),
                Diagnostic(ErrorCode(row[1]), "graph", True) if row[1] else None,
            )

        return await self._run(read)

    async def check_intent(self, revision: SourceRevision) -> None:
        def check(connection: sqlite3.Connection) -> None:
            row = connection.execute(
                "SELECT desired FROM sources WHERE id=? AND collection=?",
                (revision.source_id, revision.collection),
            ).fetchone()
            if row is None or row[0] != revision.revision_id:
                raise ChronoRAGError(
                    ErrorCode.CONFLICT, "revision is no longer the ingestion intent"
                )

        await self._run(check)

    async def resolve(self, source: SourceRef, budget: BudgetTracker) -> Chunk:
        budget.reserve(Usage())
        prepared = await self.prepared(source.revision_id)
        if prepared is not None:
            for chunk in prepared.chunks:
                if chunk.source == source:
                    return chunk
        raise ChronoRAGError(ErrorCode.NOT_FOUND, "source reference does not resolve")

    async def original(self, revision: SourceRevision, budget: BudgetTracker) -> bytes:
        budget.reserve(Usage())

        def read(connection: sqlite3.Connection) -> bytes:
            row = connection.execute(
                "SELECT r.original FROM revisions r JOIN sources s ON r.source=s.id "
                "WHERE r.id=? AND s.id=? AND s.collection=?",
                (revision.revision_id, revision.source_id, revision.collection),
            ).fetchone()
            if row is None:
                raise ChronoRAGError(ErrorCode.NOT_FOUND, "original revision does not resolve")
            return bytes(row[0])

        return await self._run(read)
