import json
import random
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from knowledge_core.corpus_store import DATABASE_PATH, CorpusStore
from knowledge_core.indexes import INDEX_PATH, IndexManager, IndexUnavailable, _client
from test_corpus_store import fixture_bundle, fixture_document


MODEL = "text-embedding-3-small"
NEW_MODEL = "text-embedding-3-large"


def fixture_embeddings(texts, model):
    vectors = [[1.0, 2.0, 0.0] if "--sandbox" in text else [0.0, 1.0, 2.0] for text in texts]
    return [vector + [1.0] for vector in vectors] if model == NEW_MODEL else vectors


class IndexTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = CorpusStore(self.root)
        self.manager = IndexManager(self.root)
        self.guide = fixture_document(content="Run Hermes with --sandbox to isolate a session.")
        self.other = fixture_document(document_id="tools", content="Configure the provider using /model.")
        self.store.apply_bundle(fixture_bundle(self.guide, self.other))

    def test_persistence_and_both_channels_after_process_restart(self):
        published = self.manager.build(MODEL, fixture_embeddings)
        self.assertEqual(published["vector_generation_id"], published["bm25_generation_id"])
        self.assertEqual(published["embedding_dimension"], 3)
        generation_path = self.root / INDEX_PATH / published["generation_id"]
        self.assertTrue((generation_path / "chroma" / "chroma.sqlite3").is_file())
        self.assertTrue((generation_path / "bm25.json").is_file())
        command = """
import json
import sys
from pathlib import Path
from knowledge_core.indexes import IndexManager
with IndexManager(Path(sys.argv[1])).open(sys.argv[2]) as active:
    print(json.dumps({
        'status': dict(active.status),
        'vector': active.vector_search([1.0, 2.0, 0.0]),
        'bm25': active.lexical_search('--sandbox'),
    }))
"""
        result = subprocess.run(
            [sys.executable, "-c", command, str(self.root), MODEL],
            capture_output=True, text=True, check=True, timeout=30,
            cwd=Path(__file__).resolve().parents[1],
        )
        evidence = json.loads(result.stdout)
        expected = self.guide.chunks[0]["chunk_id"]
        self.assertEqual(evidence["status"], published)
        self.assertEqual([hit["rank"] for hit in evidence["vector"]], [1, 2])
        self.assertEqual(evidence["vector"][0]["chunk_id"], expected)
        self.assertAlmostEqual(evidence["vector"][0]["score"], 1.0, places=6)
        self.assertAlmostEqual(evidence["vector"][1]["score"], 0.4, places=6)
        self.assertEqual([hit["chunk_id"] for hit in evidence["bm25"]], [expected])

    def test_failed_second_batch_keeps_previous_generation_and_model(self):
        old = self.manager.build(MODEL, fixture_embeddings)
        calls = []

        def fail_second_batch(texts, model):
            calls.append(len(texts))
            if len(calls) == 2:
                raise RuntimeError("fixture provider failure")
            return fixture_embeddings(texts, model)

        with patch("knowledge_core.indexes._BATCH_SIZE", 1):
            with self.assertRaisesRegex(RuntimeError, "fixture provider failure"):
                self.manager.build(NEW_MODEL, fail_second_batch)
        self.assertEqual(calls, [1, 1])
        self.assertEqual(self.store.status()["vector_generation_id"], old["generation_id"])
        self.assertEqual(self.store.status()["bm25_generation_id"], old["generation_id"])
        with self.assertRaisesRegex(IndexUnavailable, "^index_model_mismatch$"):
            self.manager.open(NEW_MODEL)
        with self.manager.open(MODEL) as active:
            self.assertTrue(active.vector_search([1, 2, 0]))

    def test_high_dimensional_cosine_vectors_survive_float32_normalization(self):
        generator = random.Random(1)
        vectors = [[generator.uniform(-1, 1) for _ in range(1536)] for _ in range(2)]
        published = self.manager.build(MODEL, lambda texts, model: vectors)
        self.assertEqual(published["embedding_dimension"], 1536)
        with self.manager.open(MODEL) as active:
            hit = active.vector_search(vectors[0], top=1)[0]
            self.assertEqual(hit["chunk_id"], self.guide.chunks[0]["chunk_id"])
            self.assertAlmostEqual(hit["score"], 1.0, places=6)

    def test_corpus_change_blocks_stale_build_then_replaces_both_indexes(self):
        old = self.manager.build(MODEL, fixture_embeddings)
        updated = fixture_document(version="v2", content="Use the --isolated flag for session isolation.")

        def replace_while_staging(texts, model):
            self.store.apply_bundle(fixture_bundle(updated), replace_document_id="guide")
            return fixture_embeddings(texts, model)

        with self.assertRaisesRegex(IndexUnavailable, "^index_changed$"):
            self.manager.build(NEW_MODEL, replace_while_staging)
        self.assertTrue((self.root / INDEX_PATH / old["generation_id"] / "manifest.json").is_file())
        self.assertNotEqual(self.store.status()["snapshot_id"], old["snapshot_id"])
        self.assertEqual(self.store.status()["index_status"], "pending")
        with self.manager.open(MODEL) as active:
            self.assertEqual(active.status["snapshot_id"], old["snapshot_id"])
            self.assertEqual(active.status["candidate_snapshot_id"], self.store.status()["snapshot_id"])
            self.assertEqual(active.status["candidate_index_status"], "pending")
            self.assertTrue(active.status["corpus_update_pending"])
            self.assertTrue(active.lexical_search("--sandbox"))
            self.assertEqual(active.lexical_search("--isolated"), [])
        new = self.manager.build(NEW_MODEL, fixture_embeddings)
        self.assertEqual(new["embedding_dimension"], 4)
        self.assertEqual(new["vector_generation_id"], new["bm25_generation_id"])
        with self.manager.open(NEW_MODEL) as active:
            self.assertFalse(active.status["corpus_update_pending"])
            self.assertNotIn(self.guide.chunks[0]["chunk_id"], active.chunks_by_id)
            self.assertTrue(active.lexical_search("--isolated"))
            self.assertEqual(active.lexical_search("--sandbox"), [])
            self.assertNotIn(self.guide.chunks[0]["chunk_id"], {
                hit["chunk_id"] for hit in active.vector_search([1, 2, 0, 1])
            })

    def test_pending_initial_snapshot_and_explicit_empty_corpus_do_not_open(self):
        with self.assertRaisesRegex(IndexUnavailable, "^index_pending$"):
            self.manager.open(MODEL)
        published = self.manager.build(MODEL, fixture_embeddings)
        self.store.deactivate("guide")
        self.store.deactivate("tools")
        with self.assertRaisesRegex(IndexUnavailable, "^index_empty$"):
            self.manager.open(MODEL)
        with self.assertRaisesRegex(IndexUnavailable, "^index_empty$"):
            self.manager.build(MODEL, fixture_embeddings)
        self.assertTrue((self.root / INDEX_PATH / published["generation_id"] / "manifest.json").is_file())

    def test_concurrent_publisher_cannot_overwrite_the_same_snapshot(self):
        old = self.manager.build(MODEL, fixture_embeddings)
        winner = None

        def publish_competing_generation(texts, model):
            nonlocal winner
            winner = IndexManager(self.root).build(NEW_MODEL, fixture_embeddings)
            return fixture_embeddings(texts, model)

        with self.assertRaisesRegex(IndexUnavailable, "^index_changed$"):
            self.manager.build(MODEL, publish_competing_generation)
        self.assertNotEqual(winner["generation_id"], old["generation_id"])
        self.assertEqual(winner["snapshot_id"], old["snapshot_id"])
        with self.manager.open(NEW_MODEL) as active:
            self.assertEqual(active.status["vector_generation_id"], winner["generation_id"])
            self.assertEqual(active.status["bm25_generation_id"], winner["generation_id"])

    def test_mixed_pointers_fail_closed(self):
        old = self.manager.build(MODEL, fixture_embeddings)
        self.manager.build(NEW_MODEL, fixture_embeddings)
        with closing(sqlite3.connect(self.root / DATABASE_PATH)) as connection:
            connection.execute("UPDATE snapshots SET bm25_generation_id = ?", (old["generation_id"],))
            connection.commit()
        with self.assertRaisesRegex(IndexUnavailable, "^index_corrupt$"):
            self.manager.open(NEW_MODEL)

    def test_bm25_tampering_is_detected(self):
        published = self.manager.build(MODEL, fixture_embeddings)
        path = self.root / INDEX_PATH / published["generation_id"] / "bm25.json"
        payload = json.loads(path.read_bytes())
        payload["document_lengths"].pop(self.guide.chunks[0]["chunk_id"])
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(IndexUnavailable, "^index_corrupt$"):
            self.manager.open(MODEL)

    def test_chroma_vector_change_is_detected_even_with_same_chunk_ids(self):
        published = self.manager.build(MODEL, fixture_embeddings)
        chroma_path = self.root / INDEX_PATH / published["generation_id"] / "chroma"
        with _client(chroma_path) as client:
            collection = client.get_collection("educational_chunks", embedding_function=None)
            collection.update(ids=[self.guide.chunks[0]["chunk_id"]], embeddings=[[0.0, 1.0, 0.0]])
        with self.assertRaisesRegex(IndexUnavailable, "^index_corrupt$"):
            self.manager.open(MODEL)

    def test_hard_link_alias_is_refused(self):
        published = self.manager.build(MODEL, fixture_embeddings)
        path = self.root / INDEX_PATH / published["generation_id"] / "bm25.json"
        filesystem_lstat = Path.lstat

        def alias_metadata(candidate):
            if candidate == path:
                return SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=0, st_nlink=2)
            return filesystem_lstat(candidate)

        with patch.object(Path, "lstat", alias_metadata):
            with self.assertRaisesRegex(IndexUnavailable, "^index_unsafe_path$"):
                self.manager.open(MODEL)

    def test_invalid_vectors_and_model_do_not_publish(self):
        with self.assertRaisesRegex(IndexUnavailable, "^embedding_model_invalid$"):
            self.manager.build("../../bad", fixture_embeddings)
        infinite = float("inf")
        for vectors in ([], [[0, 0], [1, 1]], [[infinite, 1], [1, 1]], [[1, 1], [1]]):
            with self.subTest(vectors=vectors):
                with self.assertRaisesRegex(IndexUnavailable, "^embedding_invalid$"):
                    self.manager.build(MODEL, lambda texts, model: vectors)
        self.assertFalse((self.root / INDEX_PATH).exists())
        self.assertIsNone(self.store.status()["vector_generation_id"])
        self.assertIsNone(self.store.status()["bm25_generation_id"])
        self.manager.build(MODEL, fixture_embeddings)
        with self.manager.open(MODEL) as active:
            for vector in ([1, 2], [1, infinite, 0], [1, float("nan"), 0], [0, 0, 0]):
                with self.subTest(vector=vector):
                    with self.assertRaisesRegex(IndexUnavailable, "^embedding_invalid$"):
                        active.vector_search(vector)


if __name__ == "__main__":
    unittest.main()
