import json
import os
import tempfile
import unittest
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from unittest.mock import patch

from fastapi.testclient import TestClient

from knowledge_core.corpus_sources import REGISTRY
from knowledge_core.corpus_store import CorpusStore
from knowledge_core.openai_provider import OpenAIProviderError
from knowledge_core.rag import DEFAULT_ANSWER_MODEL, DEFAULT_EMBEDDING_MODEL, RagService
from knowledge_core.web import SETTINGS_PATH, create_app
from test_corpus_store import fixture_bundle, fixture_document


LARGE = "text-embedding-3-large"
SECOND_ANSWER = "gpt-4.1-mini"
ROOT_URL = "http://127.0.0.1:8765"


def search_document(**fields):
    document = fixture_document(**fields)
    for chunk in document.chunks:
        chunk["token_estimate"] = 20
    return document


class LocalProvider:
    def usage(self):
        return {"input_tokens": 0, "output_tokens": 0, "by_model": {}}

    def __init__(self):
        self.embedding_error = None
        self.answer_model = None
        self.large_started = Event()
        self.continue_large = Event()
        self.continue_large.set()

    def embed(self, texts, model):
        if model == LARGE:
            self.large_started.set()
            if not self.continue_large.wait(timeout=15):
                raise TimeoutError("fixture timeout")
        if self.embedding_error:
            raise OpenAIProviderError(self.embedding_error)
        return [[1.0, 0.0, 0.0] if model == LARGE else [1.0, 0.0] for _ in texts]

    def answer(self, question, context, model):
        self.answer_model = model
        return {"status": "answered", "claims": [{"text": context[0]["text"], "evidence": [
            {"chunk_id": context[0]["chunk_id"], "block": 1},
        ]}]}

    def review_answer(self, question, context, draft, model):
        return {"status": "answered", "decisions": [
            {"claim_id": 1, "action": "keep", "reason": "supported", "replacement": None},
        ]}


class WebTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = CorpusStore(self.root)
        self.provider = LocalProvider()
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": ""}))

    def client(self, **options):
        app = create_app(self.root, provider_factory=lambda: self.provider, **options)
        return TestClient(app, base_url=ROOT_URL)

    def seed(self):
        document = self.document = search_document(content="Use Hermes sandbox for session isolation.")
        self.store.apply_bundle(fixture_bundle(document))
        return RagService(self.root, provider=self.provider).reindex()

    def wait_for_job(self, client, response):
        self.assertEqual(response.status_code, 202, response.text)
        identifier = response.json()["job"]["id"]
        deadline = monotonic() + 15
        while monotonic() < deadline:
            poll = client.get(f"/api/jobs/{identifier}")
            self.assertEqual(poll.status_code, 200, poll.text)
            job = poll.json()["job"]
            if job["state"] in {"succeeded", "failed"}:
                return job
            sleep(0.01)
        self.fail("Fixture job did not finish")

    def settings(self, answer_model=DEFAULT_ANSWER_MODEL, embedding_model=DEFAULT_EMBEDDING_MODEL):
        return {"answer_model": answer_model, "embedding_model": embedding_model}

    def test_host_origin_and_request_validation(self):
        with self.client() as client:
            self.assertEqual(client.get("/api/status", headers={"Host": "external.invalid"}).status_code, 400)
            self.assertEqual(client.get("/api/unknown").status_code, 404)
            for headers in ({"Origin": "https://external.invalid"}, {"Origin": "null"},
                            {"Origin": "http://127.0.0.1:9000"}, {"Sec-Fetch-Site": "cross-site"}):
                response = client.post("/api/reindex", json={}, headers=headers)
                self.assertEqual((response.status_code, response.json()), (403, {"error": "invalid_origin"}))
            self.assertIsNone(client.get("/api/status").json()["job"])
            self.assertEqual(client.post("/api/query", json={"question": " "}).json(), {"error": "invalid_question"})
            self.assertEqual(client.post("/api/query", json={"question": "hello", "api_key": "local-only"}).json(),
                             {"error": "invalid_question"})
            self.assertEqual(client.post("/api/corpus", json={"action": "import", "bundle_id": "../other"}).json(),
                             {"error": "invalid_request"})
            self.assertEqual(client.post("/api/corpus", json={"action": "replace", "bundle_id": "approved"}).json(),
                             {"error": "invalid_request"})
            self.assertEqual(client.put("/api/settings", json=self.settings(embedding_model="invalid")).json(),
                             {"error": "unsupported_model"})
            response = client.put("/api/settings", json=self.settings(), headers={"Origin": ROOT_URL})
            self.assertEqual((response.status_code, response.json()), (200, {"job": None}))

    def test_serves_only_index_and_built_assets(self):
        frontend = self.root / "frontend" / "dist"
        (frontend / "assets").mkdir(parents=True)
        (frontend / "index.html").write_text("<main>Local UI</main>", encoding="utf-8")
        (frontend / "assets" / "main.js").write_text("export {};", encoding="utf-8")
        (frontend / ".example-secret").write_text("fixture only", encoding="utf-8")
        with self.client() as client:
            home = client.get("/")
            self.assertIn("Local UI", home.text)
            self.assertIn("frame-ancestors 'none'", home.headers["Content-Security-Policy"])
            self.assertEqual(client.get("/assets/main.js").text, "export {};")
            for path in ("/.example-secret", "/assets/%2e%2e/.example-secret", "/assets/%2e%2e%5c.example-secret"):
                self.assertEqual(client.get(path).status_code, 404)

    def test_query_preserves_semantic_review_and_masks_unexpected_errors(self):
        self.seed()
        protected_value = "fixture-credential-value"
        with self.client() as client, patch.dict(os.environ, {"OPENAI_API_KEY": protected_value}):
            status = client.get("/api/status")
            self.assertTrue(status.json()["key_configured"])
            self.assertNotIn(protected_value, status.text)
            self.assertEqual(status.headers["Cache-Control"], "no-store")
            rejected = client.post("/api/query", json={"question": f"question {protected_value}"})
            self.assertEqual((rejected.status_code, rejected.json()), (422, {"error": "invalid_question"}))
            response = client.post("/api/query", json={"question": "How does Hermes sandbox work?"})
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertEqual(result["status"], "answered")
            identifier = self.document.chunks[0]["chunk_id"]
            self.assertEqual(result["sources"][0]["chunk_id"], identifier)
            for channel in ("vector", "bm25"):
                self.assertEqual(result["diagnostics"][channel]["hits"][0]["chunk_id"], identifier)
            self.assertEqual(result["diagnostics"]["final_context"][0]["chunk_id"], identifier)
            self.assertEqual(result["diagnostics"]["verification"]["verdict"], "answered")
            self.assertEqual(result["diagnostics"]["api_usage"]["by_model"], {})
            self.provider.embedding_error = protected_value
            failed = client.post("/api/query", json={"question": "How does Hermes sandbox work?"})
            self.assertEqual(failed.status_code, 502)
            self.assertNotIn(protected_value, failed.text)
            self.assertEqual(failed.json()["diagnostics"]["vector"]["error"], "operation_failed")
            self.assertEqual(failed.json()["diagnostics"]["bm25"]["state"], "ok")

    def test_answer_settings_are_independent_and_persistent(self):
        original_index = self.seed()
        with self.client() as client:
            changed = client.put("/api/settings", json=self.settings(SECOND_ANSWER))
            self.assertEqual((changed.status_code, changed.json()), (200, {"job": None}))
            self.assertEqual(self.store.status()["vector_generation_id"], original_index["generation_id"])
        with self.client() as restarted:
            self.assertEqual(restarted.get("/api/status").json()["settings"], self.settings(SECOND_ANSWER))
            query = restarted.post("/api/query", json={"question": "Hermes sandbox"})
            self.assertEqual(query.status_code, 200, query.text)
            self.assertEqual(self.provider.answer_model, SECOND_ANSWER)

    def test_embedding_switch_promotes_only_after_success_and_survives_restart(self):
        original_index = self.seed()
        self.provider.continue_large.clear()
        try:
            with self.client() as client:
                changed = client.put("/api/settings", json=self.settings(SECOND_ANSWER, LARGE))
                self.assertTrue(self.provider.large_started.wait(timeout=10))
                before = client.get("/api/status").json()
                self.assertEqual(before["settings"], self.settings())
                self.assertEqual(before["job"]["phase"], "reindexing")
                self.assertEqual(client.post("/api/reindex", json={}).status_code, 409)
                self.assertEqual(self.store.status()["vector_generation_id"], original_index["generation_id"])
                self.provider.continue_large.set()
                job = self.wait_for_job(client, changed)
                self.assertEqual(job["state"], "succeeded", job)
                self.assertEqual(job["result"]["index"]["embedding_dimension"], 3)
                self.assertNotEqual(job["result"]["index"]["generation_id"], original_index["generation_id"])
        finally:
            self.provider.continue_large.set()
        with self.client() as restarted:
            promoted = restarted.get("/api/status").json()
            self.assertEqual(promoted["settings"], self.settings(SECOND_ANSWER, LARGE))
            query = restarted.post("/api/query", json={"question": "Hermes sandbox"})
            self.assertEqual(query.status_code, 200, query.text)
            self.assertEqual(query.json()["diagnostics"]["snapshot"]["embedding_dimension"], 3)

    def test_failed_embedding_switch_retains_both_settings_and_old_generation(self):
        original_index = self.seed()
        self.provider.embedding_error = "timeout"
        with self.client() as client:
            failure = self.wait_for_job(client, client.put("/api/settings", json=self.settings(SECOND_ANSWER, LARGE)))
            self.assertEqual((failure["state"], failure["phase"], failure["error"]), ("failed", "reindexing", "timeout"))
        self.assertTrue((self.root / SETTINGS_PATH).is_file())
        self.provider.embedding_error = None
        with self.client() as restarted:
            current = restarted.get("/api/status").json()
            self.assertEqual(current["settings"], self.settings())
            self.assertEqual(current["corpus"]["vector_generation_id"], original_index["generation_id"])
            query = restarted.post("/api/query", json={"question": "Hermes sandbox"})
            self.assertEqual(query.status_code, 200, query.text)

    def test_bundle_list_is_approval_only_and_corpus_actions_serve_current_chunks(self):
        registry = self.root / REGISTRY
        registry.parent.mkdir(parents=True)
        registry.write_text(json.dumps({"schema": 1, "bundles": {"approved": {"inventory_sha256": "a" * 64}}}),
                            encoding="utf-8")
        old = search_document(content="Use the Hermes sandbox.")
        new = search_document(version="v2", content="Hermes sandbox preserves session isolation.")
        with self.client() as client:
            self.assertEqual(client.get("/api/bundles").json(), {"bundles": ["approved"]})
            denied = self.wait_for_job(client, client.post("/api/corpus", json={"action": "import", "bundle_id": "other"}))
            self.assertEqual((denied["state"], denied["error"]), ("failed", "unapproved_bundle"))
            self.assertEqual(client.get("/api/documents").json(), {"documents": []})
            with patch("knowledge_core.web.load_bundle", return_value=fixture_bundle(old)):
                imported = self.wait_for_job(client, client.post("/api/corpus", json={
                    "action": "import", "bundle_id": "approved",
                }))
            self.assertEqual(imported["state"], "succeeded", imported)
            with patch("knowledge_core.web.load_bundle", return_value=fixture_bundle(new)):
                body = {"action": "replace", "bundle_id": "approved", "document_id": "guide"}
                replaced = self.wait_for_job(client, client.post("/api/corpus", json=body))
            self.assertEqual(replaced["state"], "succeeded", replaced)
            history = client.get("/api/documents/guide/history").json()["versions"]
            self.assertEqual([(row["version"], row["active"]) for row in history], [("v1", False), ("v2", True)])
            chunks = client.get("/api/documents/guide/chunks").json()["chunks"]
            self.assertEqual(chunks, list(new.chunks))
            query = client.post("/api/query", json={"question": "Hermes sandbox"})
            self.assertEqual(query.json()["sources"][0]["chunk_id"], new.chunks[0]["chunk_id"])
            deactivated = self.wait_for_job(client, client.post("/api/corpus", json={
                "action": "deactivate", "document_id": "guide",
            }))
            self.assertEqual(deactivated["result"]["reindex_skipped"], "empty_corpus")
            self.assertEqual(client.get("/api/documents/guide/chunks").json(), {"chunks": []})
            empty = client.post("/api/query", json={"question": "Hermes sandbox"})
            self.assertEqual((empty.status_code, empty.json()["error"]), (409, "index_empty"))


if __name__ == "__main__":
    unittest.main()
