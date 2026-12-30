import hashlib
import json
import sqlite3
import stat
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

from knowledge_core.corpus_store import DATABASE_PATH, CorpusStore, CorpusStoreError


def fixture_document(
    document_id="guide", version="v1", content="Original instructions.", *, title="Guide", upstream_path=None,
):
    raw = f"# {title}\r\n\r\n{content}\r\n".encode()
    normalized = raw.replace(b"\r\n", b"\n")
    commit = version[-1] * 40
    repository = "NousResearch/hermes-agent"
    upstream_path = upstream_path or f"apps/docs/content/en/user-guide/{document_id}.md"
    source = f"https://github.com/{repository}/blob/{commit}/{upstream_path}"
    metadata = {
        "document_id": document_id,
        "version": version,
        "commit": commit,
        "title": title,
        "repository": repository,
        "upstream_path": upstream_path,
        "source_uri": source,
        "access_scope": "public",
        "license": "MIT",
        "license_path": "raw/LICENSE",
        "section_tree": [{"section_path": [title], "heading_line": 1}],
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "normalized_sha256": hashlib.sha256(normalized).hexdigest(),
        "chunk_count": 1,
    }
    chunk = {
        "chunk_id": f"{document_id}:{commit[:12]}:0001",
        "document_id": document_id,
        "version": version,
        "commit": commit,
        "ordinal": 1,
        "section_path": [title],
        "source_uri": source,
        "source_locator": source + "#L3-L3",
        "source_line_start": 3,
        "source_line_end": 3,
        "text": content,
        "text_hash": hashlib.sha256(content.encode()).hexdigest(),
        "license_path": "raw/LICENSE",
        "duplicate_of": None,
    }
    return SimpleNamespace(metadata=metadata, raw=raw, normalized=normalized, chunks=(chunk,))


def fixture_bundle(*documents):
    return SimpleNamespace(bundle_id="fixture", license_bytes=b"MIT fixture notice\n", documents=documents)


class CorpusStoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.database = self.root / DATABASE_PATH
        self.store = CorpusStore(self.root)

    def counts(self):
        with closing(sqlite3.connect(self.database)) as connection:
            return tuple(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                         for table in ("document_versions", "chunks", "snapshots", "snapshot_documents"))

    def test_empty_reads_do_not_create_storage(self):
        status, chunks = self.store.active_corpus()
        self.assertIsNone(status["snapshot_id"])
        self.assertEqual(status["document_count"], 0)
        self.assertEqual(chunks, [])
        self.assertEqual(self.store.documents(), [])
        self.assertEqual(self.store.history("guide"), [])
        self.assertEqual(self.store.events(), [])
        self.assertFalse(self.database.parent.exists())

    def test_persists_exact_document_and_chunk_provenance(self):
        document = fixture_document()
        bundle = fixture_bundle(document)
        imported = self.store.apply_bundle(bundle)
        reopened = CorpusStore(self.root)
        status, chunks = reopened.active_corpus()
        self.assertEqual(reopened.documents(), [document.metadata])
        self.assertEqual(chunks, list(document.chunks))
        self.assertEqual(status["snapshot_id"], imported["snapshot_id"])
        self.assertEqual(status["chunk_count"], 1)
        self.assertEqual(status["index_status"], "pending")
        self.assertIsNone(status["vector_generation_id"])
        self.assertIsNone(status["bm25_generation_id"])
        with closing(sqlite3.connect(self.database)) as connection:
            stored = connection.execute("SELECT raw, normalized, license FROM document_versions").fetchone()
            self.assertEqual(stored, (document.raw, document.normalized, bundle.license_bytes))
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_concurrent_repeat_uses_one_version_and_snapshot(self):
        bundle = fixture_bundle(fixture_document())
        start = Barrier(2)

        def import_bundle():
            start.wait(timeout=5)
            return CorpusStore(self.root).apply_bundle(bundle)

        with ThreadPoolExecutor(max_workers=2) as workers:
            first, second = (workers.submit(import_bundle) for _ in range(2))
            results = [first.result(timeout=15), second.result(timeout=15)]
        self.assertCountEqual([result["outcome"] for result in results], ["accepted", "noop"])
        self.assertEqual(results[0]["snapshot_id"], results[1]["snapshot_id"])
        self.assertEqual(results[0]["fingerprint"], results[1]["fingerprint"])
        self.assertEqual(self.counts(), (1, 1, 1, 1))
        self.assertEqual([event["outcome"] for event in self.store.events()], ["accepted", "noop"])

    def test_replace_is_explicit_and_preserves_history(self):
        old = fixture_document()
        new = fixture_document(version="v2", content="Updated instructions.")
        other = fixture_document(document_id="other", content="Independent instructions.")
        original = self.store.apply_bundle(fixture_bundle(other, old))
        with self.assertRaisesRegex(CorpusStoreError, "^active_version_requires_replace$"):
            self.store.apply_bundle(fixture_bundle(new))
        replaced = self.store.apply_bundle(fixture_bundle(new), replace_document_id="guide")
        self.assertNotEqual(original["fingerprint"], replaced["fingerprint"])
        self.assertEqual(self.store.active_chunks(), [*new.chunks, *other.chunks])
        history = self.store.history("guide")
        self.assertEqual([(row["version"], row["active"], row["snapshot_ids"]) for row in history], [
            ("v1", False, [original["snapshot_id"]]), ("v2", True, [replaced["snapshot_id"]]),
        ])
        self.assertEqual(self.store.apply_bundle(fixture_bundle(new), replace_document_id="guide")["outcome"], "noop")
        with self.assertRaisesRegex(CorpusStoreError, "^historical_version$"):
            self.store.apply_bundle(fixture_bundle(old), replace_document_id="guide")
        self.assertEqual(self.counts(), (3, 3, 2, 4))

    def test_deactivate_only_changes_membership_and_prevents_implicit_reactivation(self):
        bundle = fixture_bundle(fixture_document())
        self.store.apply_bundle(bundle)
        removed = self.store.deactivate("guide")
        self.assertEqual(removed["document_count"], 0)
        self.assertEqual(self.store.active_chunks(), [])
        self.assertEqual(self.store.documents(), [])
        self.assertFalse(self.store.history("guide")[0]["active"])
        for change in (lambda: self.store.apply_bundle(bundle), lambda: self.store.deactivate("guide")):
            with self.assertRaises(CorpusStoreError):
                change()
        self.assertEqual(self.store.status()["snapshot_id"], removed["snapshot_id"])
        self.assertEqual(self.counts(), (1, 1, 2, 1))

    def test_duplicate_content_under_new_identifier_rolls_back_entire_bundle(self):
        baseline = self.store.apply_bundle(fixture_bundle(fixture_document()))
        new = fixture_document(document_id="new", content="Other content.")
        duplicate = fixture_document(document_id="renamed")
        with self.assertRaisesRegex(CorpusStoreError, "^duplicate_document_content$"):
            self.store.apply_bundle(fixture_bundle(new, duplicate))
        self.assertEqual(self.store.history("new"), [])
        self.assertEqual(self.store.status()["snapshot_id"], baseline["snapshot_id"])
        self.assertEqual(self.counts(), (1, 1, 1, 1))
        event = self.store.events()[-1]
        self.assertEqual((event["outcome"], event["reason"]), ("rejected", "duplicate_document_content"))
        self.assertEqual(event["previous_snapshot_id"], event["snapshot_id"])

    def test_immutable_version_and_chunk_id_conflicts_leave_active_snapshot(self):
        original = fixture_document()
        baseline = self.store.apply_bundle(fixture_bundle(original))
        conflict = fixture_document(content="Different instructions with the same version.")
        with self.assertRaisesRegex(CorpusStoreError, "^immutable_version_conflict$"):
            self.store.apply_bundle(fixture_bundle(conflict), replace_document_id="guide")
        new = fixture_document(version="v2", content="Updated instructions.")
        new.chunks[0]["chunk_id"] = original.chunks[0]["chunk_id"]
        with self.assertRaisesRegex(CorpusStoreError, "^chunk_id_conflict$"):
            self.store.apply_bundle(fixture_bundle(new), replace_document_id="guide")
        self.assertEqual(self.store.status()["snapshot_id"], baseline["snapshot_id"])
        self.assertEqual(self.counts(), (1, 1, 1, 1))

    def test_historical_source_identity_rejects_switches_and_reused_paths(self):
        original = fixture_document()
        original_snapshot = self.store.apply_bundle(fixture_bundle(original))["snapshot_id"]
        moved = fixture_document(version="v2", content="New content.", upstream_path="apps/docs/content/en/other.md")
        with self.assertRaisesRegex(CorpusStoreError, "^source_identity_conflict$"):
            self.store.apply_bundle(fixture_bundle(moved), replace_document_id="guide")
        self.assertEqual(self.store.status()["snapshot_id"], original_snapshot)
        deactivated_snapshot = self.store.deactivate("guide")["snapshot_id"]
        reassigned = fixture_document(
            document_id="new-guide", content="New content.", upstream_path="apps/docs/content/en/user-guide/GUIDE.md",
        )
        with self.assertRaisesRegex(CorpusStoreError, "^source_identity_conflict$"):
            self.store.apply_bundle(fixture_bundle(reassigned))
        self.assertEqual(self.store.status()["snapshot_id"], deactivated_snapshot)
        self.assertEqual(self.counts(), (1, 1, 2, 1))
        self.assertEqual(self.store.events()[-1]["reason"], "source_identity_conflict")

    def test_active_duplicate_links_are_recomputed_without_changing_stored_provenance(self):
        first = fixture_document(document_id="first", title="First")
        second = fixture_document(document_id="second", title="Second")
        third = fixture_document(document_id="third", title="Third")
        first_id = first.chunks[0]["chunk_id"]
        second_id = second.chunks[0]["chunk_id"]
        second.chunks[0]["duplicate_of"] = first_id
        third.chunks[0]["duplicate_of"] = first_id
        self.store.apply_bundle(fixture_bundle(third, first, second))
        self.assertEqual(self.store.active_chunks(), [*first.chunks, *second.chunks, *third.chunks])

        self.store.deactivate("first")
        status, active = self.store.active_corpus()
        self.assertEqual(status["chunk_count"], 2)
        self.assertEqual(active, [
            {**second.chunks[0], "duplicate_of": None},
            {**third.chunks[0], "duplicate_of": second_id},
        ])
        with closing(sqlite3.connect(self.database)) as connection:
            stored = connection.execute("SELECT metadata_json FROM chunks ORDER BY chunk_id")
            self.assertEqual([json.loads(row[0]) for row in stored], [*first.chunks, *second.chunks, *third.chunks])

    def test_sqlite_error_after_pointer_update_rolls_back_snapshot_and_audits_rejection(self):
        original = fixture_document()
        baseline = self.store.apply_bundle(fixture_bundle(original))
        with closing(sqlite3.connect(self.database)) as connection:
            connection.execute("""
                CREATE TRIGGER fail_accepted BEFORE INSERT ON events
                WHEN NEW.outcome = 'accepted'
                BEGIN SELECT RAISE(ABORT, 'test write failure'); END
            """)
        new = fixture_document(version="v2", content="Updated instructions.")
        with self.assertRaisesRegex(CorpusStoreError, "^storage_error$"):
            self.store.apply_bundle(fixture_bundle(new), replace_document_id="guide")
        self.assertEqual(self.store.active_chunks(), list(original.chunks))
        self.assertEqual(self.store.status()["snapshot_id"], baseline["snapshot_id"])
        self.assertEqual(self.counts(), (1, 1, 1, 1))
        self.assertEqual([(event["outcome"], event["reason"]) for event in self.store.events()], [
            ("accepted", None), ("rejected", "storage_error"),
        ])

    def test_external_failure_journal_persists_allowlisted_reasons(self):
        self.store.record_rejection("import", "invalid_source")
        self.store.record_rejection("replace", "unvetted provider text")
        events = CorpusStore(self.root).events()
        self.assertEqual([event["reason"] for event in events], ["invalid_source", "invalid_bundle"])
        self.assertEqual([event["snapshot_id"] for event in events], [None, None])

    def test_guard_rejects_forbidden_project_root_without_any_filesystem_inspection(self):
        with patch.object(Path, "lstat", side_effect=AssertionError("filesystem inspection")):
            for name in ("_PRIVATE_CORPORATE", "_private_corporate.", "_private_corporate ", "_PRIVA~1"):
                with self.subTest(name=name), self.assertRaisesRegex(CorpusStoreError, "^unsafe_path$"):
                    CorpusStore(self.root / name).status()

    def test_guard_rejects_linked_database_sidecar_before_opening_sqlite(self):
        linked_sidecar = self.database.with_suffix(".sqlite3-wal")
        filesystem_lstat = Path.lstat

        def lstat(path):
            if path == linked_sidecar:
                return SimpleNamespace(st_file_attributes=0, st_mode=stat.S_IFREG, st_nlink=2)
            return filesystem_lstat(path)

        with (patch.object(Path, "lstat", lstat),
              patch("knowledge_core.corpus_store.sqlite3.connect", side_effect=AssertionError("SQLite open"))):
            with self.assertRaisesRegex(CorpusStoreError, "^unsafe_path$"):
                self.store.apply_bundle(fixture_bundle(fixture_document()))


if __name__ == "__main__":
    unittest.main()
