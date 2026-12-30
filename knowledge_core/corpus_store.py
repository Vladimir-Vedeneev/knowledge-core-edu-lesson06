"""Local SQLite snapshots of the validated educational corpus."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from scripts.prepare_corpus import safe_path

if TYPE_CHECKING:
    from knowledge_core.corpus_sources import Bundle, DocumentInput


DATABASE_PATH = Path("storage/educational/corpus.sqlite3")
SCHEMA_VERSION = 1
OPERATIONS = frozenset({"import", "replace", "deactivate"})
REJECTION_REASONS = frozenset({
    "active_version_requires_replace", "checksum_mismatch", "chunk_id_conflict",
    "document_not_active", "duplicate_document_content", "historical_version",
    "immutable_version_conflict", "invalid_artifacts", "invalid_bundle", "invalid_bundle_id",
    "invalid_inventory", "invalid_markdown", "invalid_registry", "invalid_source",
    "prohibited_content", "source_identity_conflict", "storage_error", "unapproved_bundle", "unsafe_path",
    "unsupported_schema", "wrong_replace_bundle",
})

SCHEMA = (
    """CREATE TABLE document_versions (
        id INTEGER PRIMARY KEY,
        document_id TEXT NOT NULL,
        version TEXT NOT NULL,
        digest TEXT NOT NULL,
        raw_sha256 TEXT NOT NULL,
        normalized_sha256 TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        raw BLOB NOT NULL,
        normalized BLOB NOT NULL,
        license BLOB NOT NULL,
        UNIQUE (document_id, version),
        UNIQUE (id, document_id)
    )""",
    "CREATE INDEX document_raw_sha ON document_versions (raw_sha256)",
    "CREATE INDEX document_normalized_sha ON document_versions (normalized_sha256)",
    """CREATE TABLE chunks (
        chunk_id TEXT PRIMARY KEY,
        version_id INTEGER NOT NULL REFERENCES document_versions (id),
        ordinal INTEGER NOT NULL,
        metadata_json TEXT NOT NULL,
        UNIQUE (version_id, ordinal)
    )""",
    """CREATE TABLE snapshots (
        id INTEGER PRIMARY KEY,
        fingerprint TEXT NOT NULL,
        index_status TEXT NOT NULL DEFAULT 'pending',
        vector_generation_id TEXT,
        bm25_generation_id TEXT,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE snapshot_documents (
        snapshot_id INTEGER NOT NULL REFERENCES snapshots (id),
        document_id TEXT NOT NULL,
        version_id INTEGER NOT NULL,
        PRIMARY KEY (snapshot_id, document_id),
        FOREIGN KEY (version_id, document_id) REFERENCES document_versions (id, document_id)
    )""",
    "CREATE INDEX document_snapshot_history ON snapshot_documents (version_id, snapshot_id)",
    """CREATE TABLE active_snapshot (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        snapshot_id INTEGER NOT NULL REFERENCES snapshots (id)
    )""",
    """CREATE TABLE events (
        event_id INTEGER PRIMARY KEY,
        operation TEXT NOT NULL,
        outcome TEXT NOT NULL CHECK (outcome IN ('accepted', 'noop', 'rejected')),
        reason TEXT,
        previous_snapshot_id INTEGER REFERENCES snapshots (id),
        snapshot_id INTEGER REFERENCES snapshots (id),
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""",
)


class CorpusStoreError(ValueError):
    """A machine-readable failure safe to display and use in the local journal."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class CorpusStore:
    def __init__(self, project_root: Path):
        self._root = project_root.absolute()

    def _database(self, *, create: bool) -> Path:
        anchor = Path(self._root.anchor)
        relative = self._root.relative_to(anchor) / DATABASE_PATH
        try:
            # SQLite can open recovery files itself. Guard them along with the database.
            for suffix in ("", "-journal", "-wal", "-shm"):
                path = safe_path(anchor, relative.with_name(relative.name + suffix))
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                if not stat.S_ISREG(info.st_mode):
                    raise CorpusStoreError("unsafe_path")
            path = anchor / relative
            if create:
                path.parent.mkdir(parents=True, exist_ok=True)
            return path
        except (ValueError, OSError):
            raise CorpusStoreError("unsafe_path") from None

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection | None]:
        path = self._database(create=False)
        if not path.is_file():
            yield None
            return
        connection = None
        try:
            connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.execute("BEGIN")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, SCHEMA_VERSION):
                raise CorpusStoreError("unsupported_schema")
            yield connection if version == SCHEMA_VERSION else None
        except sqlite3.Error:
            raise CorpusStoreError("storage_error") from None
        finally:
            if connection is not None:
                connection.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        path = self._database(create=True)
        connection = sqlite3.connect(path, isolation_level=None, timeout=10)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute("BEGIN IMMEDIATE")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in SCHEMA:
                    connection.execute(statement)
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif version != SCHEMA_VERSION:
                raise CorpusStoreError("unsupported_schema")
            yield connection
            connection.commit()
        finally:
            # Closing a connection with an open transaction rolls it back.
            connection.close()

    @staticmethod
    def _status(connection: sqlite3.Connection | None, *, ready_only: bool = False) -> dict:
        row = None if connection is None else connection.execute("""
            SELECT s.id AS snapshot_id, s.fingerprint, s.index_status,
                   s.vector_generation_id, s.bm25_generation_id,
                   (SELECT COUNT(*) FROM snapshot_documents d WHERE d.snapshot_id = s.id) AS document_count,
                   (SELECT COUNT(*) FROM snapshot_documents d JOIN chunks c ON c.version_id = d.version_id
                    WHERE d.snapshot_id = s.id) AS chunk_count
            FROM active_snapshot a JOIN snapshots s ON s.id = CASE WHEN ? THEN (
                SELECT MAX(id) FROM snapshots
                WHERE id <= a.snapshot_id AND index_status = 'ready'
                    AND vector_generation_id = bm25_generation_id
            ) ELSE a.snapshot_id END
        """, (ready_only,)).fetchone()
        if row is not None:
            return dict(row)
        return {
            "snapshot_id": None,
            "fingerprint": None,
            "index_status": "pending",
            "vector_generation_id": None,
            "bm25_generation_id": None,
            "document_count": 0,
            "chunk_count": 0,
        }

    def status(self) -> dict:
        with self._read() as connection:
            return self._status(connection)

    def publish_index_generation(self, expected: dict, generation_id: str) -> dict:
        """Switch both pointers only if the active snapshot and both old pointers still match."""
        try:
            with self._write() as connection:
                updated = connection.execute("""
                    UPDATE snapshots
                    SET index_status = 'ready', vector_generation_id = ?, bm25_generation_id = ?
                    WHERE id = (SELECT snapshot_id FROM active_snapshot WHERE singleton = 1)
                        AND id = ? AND fingerprint = ? AND index_status = ?
                        AND vector_generation_id IS ? AND bm25_generation_id IS ?
                """, (generation_id, generation_id, expected["snapshot_id"], expected["fingerprint"],
                      expected["index_status"], expected["vector_generation_id"],
                      expected["bm25_generation_id"]))
                if updated.rowcount != 1:
                    raise CorpusStoreError("index_changed")
                return self._status(connection)
        except sqlite3.Error:
            raise CorpusStoreError("storage_error") from None

    def documents(self) -> list[dict]:
        with self._read() as connection:
            if connection is None:
                return []
            active = connection.execute("SELECT snapshot_id FROM active_snapshot").fetchone()
            return self._documents(connection, active["snapshot_id"]) if active else []

    @staticmethod
    def _documents(connection: sqlite3.Connection | None, snapshot_id: int | None) -> list[dict]:
        if connection is None or snapshot_id is None:
            return []
        rows = connection.execute("""
            SELECT v.metadata_json FROM snapshot_documents d
            JOIN document_versions v ON v.id = d.version_id
            WHERE d.snapshot_id = ? ORDER BY d.document_id
        """, (snapshot_id,))
        return [json.loads(row[0]) for row in rows]

    def history(self, document_id: str) -> list[dict]:
        with self._read() as connection:
            if connection is None:
                return []
            snapshot = self._status(connection)["snapshot_id"]
            versions = connection.execute("""
                SELECT id, metadata_json FROM document_versions
                WHERE document_id = ? ORDER BY id
            """, (document_id,))
            history = []
            for row in versions:
                snapshot_ids = [entry[0] for entry in connection.execute("""
                    SELECT snapshot_id FROM snapshot_documents
                    WHERE version_id = ? ORDER BY snapshot_id
                """, (row["id"],))]
                history.append({
                    **json.loads(row["metadata_json"]),
                    "storage_version_id": row["id"],
                    "active": snapshot in snapshot_ids,
                    "snapshot_ids": snapshot_ids,
                })
            return history

    def active_chunks(self) -> list[dict]:
        return self.active_corpus()[1]

    def active_corpus(self) -> tuple[dict, list[dict]]:
        """Read one consistent snapshot and link duplicates within its active chunks."""
        with self._read() as connection:
            status = self._status(connection)
            return status, self._chunks(connection, status["snapshot_id"])

    def serving_status(self) -> tuple[dict, dict]:
        """Read the document candidate and complete retrieval snapshot together."""
        with self._read() as connection:
            return self._status(connection), self._status(connection, ready_only=True)

    def serving_corpus(self) -> tuple[dict, dict, list[dict]]:
        with self._read() as connection:
            candidate = self._status(connection)
            serving = self._status(connection, ready_only=True)
            return candidate, serving, self._chunks(connection, serving["snapshot_id"])

    def graph_corpus(self) -> tuple[dict, dict, list[dict], list[dict]]:
        """Read the document versions and chunks from one published retrieval snapshot."""
        with self._read() as connection:
            candidate = self._status(connection)
            serving = self._status(connection, ready_only=True)
            snapshot_id = serving["snapshot_id"]
            return candidate, serving, self._documents(connection, snapshot_id), self._chunks(connection, snapshot_id)

    @staticmethod
    def _chunks(connection: sqlite3.Connection | None, snapshot_id: int | None) -> list[dict]:
        if connection is None or snapshot_id is None:
            return []
        rows = connection.execute("""
            SELECT c.metadata_json FROM snapshot_documents d
            JOIN chunks c ON c.version_id = d.version_id
            WHERE d.snapshot_id = ? ORDER BY d.document_id, c.ordinal
        """, (snapshot_id,))
        first_by_hash = {}
        chunks = []
        for row in rows:
            chunk = json.loads(row[0])
            chunk_id = chunk["chunk_id"]
            first = first_by_hash.setdefault(chunk["text_hash"], chunk_id)
            chunk["duplicate_of"] = first if first != chunk_id else None
            chunks.append(chunk)
        return chunks

    def events(self) -> list[dict]:
        with self._read() as connection:
            if connection is None:
                return []
            return [dict(row) for row in connection.execute("SELECT * FROM events ORDER BY event_id")]

    @staticmethod
    def _event(
        connection: sqlite3.Connection, operation: str, outcome: str, reason: str | None,
        previous_snapshot_id: int | None, snapshot_id: int | None,
    ) -> None:
        connection.execute("""
            INSERT INTO events (operation, outcome, reason, previous_snapshot_id, snapshot_id)
            VALUES (?, ?, ?, ?, ?)
        """, (operation, outcome, reason, previous_snapshot_id, snapshot_id))

    def record_rejection(self, operation: str, reason: str) -> None:
        if operation not in OPERATIONS:
            raise CorpusStoreError("invalid_bundle")
        if reason not in REJECTION_REASONS:
            reason = "invalid_bundle"
        try:
            with self._write() as connection:
                snapshot = self._status(connection)["snapshot_id"]
                self._event(connection, operation, "rejected", reason, snapshot, snapshot)
        except sqlite3.Error:
            raise CorpusStoreError("storage_error") from None

    def _change(self, operation: str, stage: Callable[[sqlite3.Connection, dict[str, int]], None]) -> dict:
        try:
            with self._write() as connection:
                previous = self._status(connection)["snapshot_id"]
                members = dict(connection.execute("""
                    SELECT document_id, version_id FROM snapshot_documents WHERE snapshot_id = ?
                """, (previous,)).fetchall())
                candidate = members.copy()
                stage(connection, candidate)
                if candidate == members:
                    self._event(connection, operation, "noop", "unchanged", previous, previous)
                    return {**self._status(connection), "operation": operation, "outcome": "noop"}
                snapshot = self._publish(connection, candidate)
                self._event(connection, operation, "accepted", None, previous, snapshot)
                return {**self._status(connection), "operation": operation, "outcome": "accepted"}
        except (CorpusStoreError, sqlite3.Error) as error:
            reason = error.reason if isinstance(error, CorpusStoreError) else "storage_error"
            try:
                self.record_rejection(operation, reason)
            except CorpusStoreError:
                # Preserve the original safe reason if the journal is also unavailable.
                pass
            raise CorpusStoreError(reason) from None

    @staticmethod
    def _publish(connection: sqlite3.Connection, members: dict[str, int]) -> int:
        fingerprints = [connection.execute("""
            SELECT document_id, version, digest FROM document_versions WHERE id = ?
        """, (version_id,)).fetchone() for _, version_id in sorted(members.items())]
        fingerprint = _hash(_json([list(row) for row in fingerprints]).encode("utf-8"))
        snapshot_id = connection.execute("INSERT INTO snapshots (fingerprint) VALUES (?)", (fingerprint,)).lastrowid
        connection.executemany("""
            INSERT INTO snapshot_documents (snapshot_id, document_id, version_id) VALUES (?, ?, ?)
        """, [(snapshot_id, document_id, version_id) for document_id, version_id in members.items()])
        connection.execute("""
            INSERT INTO active_snapshot (singleton, snapshot_id) VALUES (1, ?)
            ON CONFLICT (singleton) DO UPDATE SET snapshot_id = excluded.snapshot_id
        """, (snapshot_id,))
        return snapshot_id

    def apply_bundle(self, bundle: Bundle, *, replace_document_id: str | None = None) -> dict:
        operation = "import" if replace_document_id is None else "replace"

        def stage(connection: sqlite3.Connection, members: dict[str, int]) -> None:
            if not bundle.documents:
                raise CorpusStoreError("invalid_bundle")
            document_ids = [document.metadata["document_id"] for document in bundle.documents]
            if len(set(document_ids)) != len(document_ids):
                raise CorpusStoreError("invalid_bundle")
            if replace_document_id is not None:
                if document_ids != [replace_document_id]:
                    raise CorpusStoreError("wrong_replace_bundle")
                if replace_document_id not in members:
                    raise CorpusStoreError("document_not_active")
            for document in bundle.documents:
                document_id = document.metadata["document_id"]
                members[document_id] = self._stage_document(
                    connection, document, bundle.license_bytes, members.get(document_id), operation,
                )

        return self._change(operation, stage)

    @staticmethod
    def _stage_document(
        connection: sqlite3.Connection, document: DocumentInput, license_bytes: bytes,
        active_version_id: int | None, operation: str,
    ) -> int:
        metadata = document.metadata
        document_id, version = metadata["document_id"], metadata["version"]
        repository = metadata["repository"].casefold()
        upstream_path = metadata["upstream_path"].casefold()
        identity_conflict = connection.execute("""
            WITH identities AS (
                SELECT document_id,
                       lower(json_extract(metadata_json, '$.repository')) AS repository,
                       lower(json_extract(metadata_json, '$.upstream_path')) AS upstream_path
                FROM document_versions
            )
            SELECT 1 FROM identities
            WHERE (document_id = ? AND (repository IS NOT ? OR upstream_path IS NOT ?))
               OR (document_id <> ? AND repository = ? AND upstream_path = ?)
            LIMIT 1
        """, (document_id, repository, upstream_path, document_id, repository, upstream_path)).fetchone()
        if identity_conflict is not None:
            raise CorpusStoreError("source_identity_conflict")
        raw_hash, normalized_hash = _hash(document.raw), _hash(document.normalized)
        if raw_hash != metadata["raw_sha256"] or normalized_hash != metadata["normalized_sha256"]:
            raise CorpusStoreError("checksum_mismatch")
        if len(document.chunks) != metadata["chunk_count"]:
            raise CorpusStoreError("invalid_bundle")
        digest = _hash(_json({
            "document": metadata,
            "chunks": document.chunks,
            "license_sha256": _hash(license_bytes),
        }).encode("utf-8"))
        existing = connection.execute("""
            SELECT id, digest FROM document_versions WHERE document_id = ? AND version = ?
        """, (document_id, version)).fetchone()
        if existing is not None:
            if existing["digest"] != digest:
                raise CorpusStoreError("immutable_version_conflict")
            if existing["id"] == active_version_id:
                return existing["id"]
            raise CorpusStoreError("historical_version")
        if operation == "import":
            if active_version_id is not None:
                raise CorpusStoreError("active_version_requires_replace")
            if connection.execute("SELECT 1 FROM document_versions WHERE document_id = ?", (document_id,)).fetchone():
                raise CorpusStoreError("document_not_active")
        duplicate = connection.execute("""
            SELECT 1 FROM document_versions
            WHERE (raw_sha256 = ? OR normalized_sha256 = ?) AND document_id <> ? LIMIT 1
        """, (raw_hash, normalized_hash, document_id)).fetchone()
        if duplicate is not None:
            raise CorpusStoreError("duplicate_document_content")
        version_id = connection.execute("""
            INSERT INTO document_versions
                (document_id, version, digest, raw_sha256, normalized_sha256, metadata_json, raw, normalized, license)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (document_id, version, digest, raw_hash, normalized_hash, _json(metadata),
              document.raw, document.normalized, license_bytes)).lastrowid
        try:
            connection.executemany("""
                INSERT INTO chunks (chunk_id, version_id, ordinal, metadata_json) VALUES (?, ?, ?, ?)
            """, [(chunk["chunk_id"], version_id, chunk["ordinal"], _json(chunk)) for chunk in document.chunks])
        except sqlite3.IntegrityError as error:
            if error.sqlite_errorname == "SQLITE_CONSTRAINT_PRIMARYKEY":
                raise CorpusStoreError("chunk_id_conflict") from None
            raise
        return version_id

    def deactivate(self, document_id: str) -> dict:
        def stage(connection: sqlite3.Connection, members: dict[str, int]) -> None:
            if document_id not in members:
                raise CorpusStoreError("document_not_active")
            del members[document_id]

        return self._change("deactivate", stage)
