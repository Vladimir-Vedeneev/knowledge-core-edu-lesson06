import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from api.documents import app as documents_app
from api.query import app as query_app
from public_api import INSUFFICIENT, corpus, public_answer
from public_quota import reserve


class PublicRoutesTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(query_app)
        self.config = patch.dict(os.environ, {
            "LESSON06_OPENAI_API_KEY": "unit-test-key",
            "LESSON06_QUOTA_VERIFIED": "yes",
        })
        self.config.start()
        self.addCleanup(self.config.stop)

    def test_documents_are_public_metadata_only(self):
        response = TestClient(documents_app).get("/api/documents")
        self.assertEqual(response.status_code, 200)
        rows = response.json()["documents"]
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertEqual(set(row), {"document_id", "title", "version", "source_uri"})

    def test_routes_and_invalid_requests_never_reserve(self):
        with patch("public_api.reserve", new_callable=AsyncMock) as quota:
            for path in ("/api/settings", "/api/reindex", "/api/corpus", "/docs", "/openapi.json"):
                self.assertEqual(self.client.post(path, json={"question": "Hermes"}).status_code, 404)
            self.assertEqual(self.client.get("/api/query").status_code, 405)
            for body in (
                b'{"question":"x","question":"y"}', b'{"question":3}', b'{"question":" "}',
                b'{"question":"x","model":"y"}', b'{"question":"file:/internal"}',
                rb'{"question":"\u0000"}', b'{"question":"' + b'a' * 801 + b'"}',
                b'{"question":"' + b' ' * 5000 + b'"}',
            ):
                response = self.client.post("/api/query", content=body, headers={"Content-Type": "application/json"})
                self.assertEqual(response.status_code, 400)
            quota.assert_not_awaited()

    def test_quota_and_verification_gate_precede_provider(self):
        with (
            patch("public_api.reserve", new_callable=AsyncMock, return_value=False) as quota,
            patch("public_api.search", new_callable=AsyncMock) as provider,
        ):
            with patch.dict(os.environ, {"LESSON06_QUOTA_VERIFIED": ""}):
                self.assertEqual(self.client.post("/api/query", json={"question": "Hermes"}).status_code, 503)
            quota.assert_not_awaited()
            response = self.client.post("/api/query", json={"question": "Hermes"})
            self.assertEqual(response.status_code, 429)
            provider.assert_not_awaited()

    def test_output_contains_only_resolved_public_citations(self):
        documents, chunks, _ = corpus()
        chunk = next(iter(chunks.values()))
        claim = {"text": "Consult the guide.", "evidence": [{"chunk_id": chunk["chunk_id"], "block": 1}]}
        output = public_answer({"status": "answered", "claims": [claim]}, [chunk], documents)
        self.assertEqual(output["sources"][0]["url"], chunk["source_locator"])
        self.assertEqual(public_answer({"status": "insufficient", "claims": []}, [], documents), INSUFFICIENT)
        claim["evidence"][0]["block"] = 10_000
        with self.assertRaises(ValueError):
            public_answer({"status": "answered", "claims": [claim]}, [chunk], documents)


class FakeBlob:
    def __init__(self, *, race=False, lose_ack=False):
        self.objects = set()
        self.barrier = asyncio.Barrier(2) if race else None
        self.lose_ack = lose_ack

    async def query_blobs(self, **kwargs):
        observed = sorted(self.objects)
        if self.barrier:
            await self.barrier.wait()
        for path in observed:
            yield SimpleNamespace(pathname=path)

    async def put_blob(self, path, body, **kwargs):
        if kwargs.get("allow_overwrite") is not False or kwargs.get("add_random_suffix") is not False:
            raise AssertionError("expected create-only write")
        if path in self.objects:
            raise RuntimeError("already present")
        self.objects.add(path)
        if self.lose_ack:
            raise TimeoutError
        return SimpleNamespace(pathname=path, etag='"ack"')


class PublicQuotaTest(unittest.IsolatedAsyncioTestCase):
    async def test_two_readers_cannot_reserve_same_slot(self):
        blob = FakeBlob(race=True)
        self.assertEqual(sum(await asyncio.gather(reserve(client=blob), reserve(client=blob))), 1)
        self.assertEqual(len(blob.objects), 1)

    async def test_lost_acknowledgment_consumes_slot_without_grant(self):
        blob = FakeBlob(lose_ack=True)
        self.assertFalse(await reserve(client=blob))
        self.assertEqual(len(blob.objects), 1)

    async def test_quota_exhaustion_survives_new_calls(self):
        blob = FakeBlob()
        for _ in range(100):
            self.assertTrue(await reserve(client=blob))
        self.assertFalse(await reserve(client=blob))
        self.assertEqual(len(blob.objects), 100)
