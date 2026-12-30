import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from knowledge_core.corpus import main
from knowledge_core.corpus_store import CorpusStore
from scripts.prepare_corpus import file_bytes


PROJECT = Path(__file__).resolve().parents[1]
CORPUS = Path("data/educational")
DEMO = "remote-config-v1-0-2"


class CorpusCliTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = CorpusStore(self.root)
        paths = [CORPUS / name for name in ("approved_bundles.json", "manifest.jsonl", "chunks.jsonl")]
        for bundle in (CORPUS, CORPUS / "imports" / DEMO):
            inventory_path = bundle / "sources.json"
            inventory = json.loads(file_bytes(PROJECT, inventory_path))
            paths.extend((inventory_path, bundle / inventory["license_path"]))
            paths.extend(bundle / doc["raw_path"] for doc in inventory["documents"])
        manifest = file_bytes(PROJECT, CORPUS / "manifest.jsonl").splitlines()
        self.expected_documents = [json.loads(line) for line in manifest]
        paths.extend(CORPUS / doc["normalized_path"] for doc in self.expected_documents)
        for relative in paths:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(file_bytes(PROJECT, relative))

    def command(self, *arguments: str, returncode: int = 0):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = main(list(arguments), project_root=self.root)
        self.assertEqual(result, returncode, stderr.getvalue())
        return json.loads(stdout.getvalue()) if returncode == 0 else stderr.getvalue()

    def test_initial_repeat_replace_reject_and_deactivate(self):
        self.assertIsNone(self.command("status")["snapshot_id"])
        first = self.command("import", "initial")
        self.assertEqual((first["document_count"], first["chunk_count"]), (12, 221))
        self.assertEqual(first["index_status"], "pending")
        self.assertIsNone(first["vector_generation_id"])
        self.assertIsNone(first["bm25_generation_id"])
        self.assertEqual(self.command("documents"), self.expected_documents)
        first_chunks = [json.loads(line) for line in file_bytes(PROJECT, CORPUS / "chunks.jsonl").splitlines()]
        self.assertEqual(self.store.active_chunks(), first_chunks)

        again = self.command("import", "initial")
        self.assertEqual(again["outcome"], "noop")
        self.assertEqual(again["snapshot_id"], first["snapshot_id"])
        self.assertEqual(again["fingerprint"], first["fingerprint"])

        self.command("import", "unapproved", returncode=1)
        self.assertEqual(self.command("status")["snapshot_id"], first["snapshot_id"])
        self.assertEqual(self.command("events")[-1]["reason"], "unapproved_bundle")

        replaced = self.command("replace", "remote-config", DEMO)
        self.assertNotEqual(replaced["snapshot_id"], first["snapshot_id"])
        self.assertNotEqual(replaced["fingerprint"], first["fingerprint"])
        history = self.command("history", "remote-config")
        self.assertEqual([(doc["version"], doc["active"]) for doc in history], [("v1.1.2", False), ("v1.0.2", True)])
        self.assertNotEqual(history[0]["raw_sha256"], history[1]["raw_sha256"])
        active = self.store.active_chunks()
        self.assertEqual([c for c in active if c["document_id"] != "remote-config"],
                         [c for c in first_chunks if c["document_id"] != "remote-config"])
        updated_chunks = [c for c in active if c["document_id"] == "remote-config"]
        self.assertTrue(updated_chunks)
        self.assertEqual({c["version"] for c in updated_chunks}, {"v1.0.2"})
        self.assertTrue(all(":750c82d8c6ea:" in c["chunk_id"] for c in updated_chunks))
        self.assertTrue(all("/blob/750c82d8c6ea29fe0d431cd71d4baef86692eb64/" in c["source_locator"] for c in updated_chunks))

        disabled = self.command("deactivate", "remote-config")
        self.assertEqual(disabled["document_count"], 11)
        self.assertEqual(disabled["chunk_count"], len(active) - len(updated_chunks))
        self.assertEqual([doc["active"] for doc in self.command("history", "remote-config")], [False, False])
        self.assertEqual([event["outcome"] for event in self.command("events")],
                         ["accepted", "noop", "rejected", "accepted", "accepted"])

    def test_deactivation_recomputes_active_duplicate_reference(self):
        self.command("import", "initial")
        duplicate_id = "quickstart:d8778557d325:0007"
        original_id = "installation:d8778557d325:0005"
        before = {chunk["chunk_id"]: chunk for chunk in self.store.active_chunks()}
        self.assertEqual(before[duplicate_id]["duplicate_of"], original_id)

        result = self.command("deactivate", "installation")
        self.assertEqual((result["document_count"], result["chunk_count"]), (11, 204))
        after = {chunk["chunk_id"]: chunk for chunk in self.store.active_chunks()}
        self.assertNotIn(original_id, after)
        self.assertEqual(after[duplicate_id], {**before[duplicate_id], "duplicate_of": None})
