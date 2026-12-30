import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient

from knowledge_core.corpus_sources import DocumentInput, load_bundle
from knowledge_core.corpus_store import DATABASE_PATH, CorpusStore
from knowledge_core.web import create_app
from scripts.prepare_corpus import DOCS_PREFIX, render_outputs
from test_corpus_store import fixture_bundle, fixture_document


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class KnowledgeGraphTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = CorpusStore(self.root)
        self.provider_factory = Mock(side_effect=AssertionError("Graph reads do not construct a provider"))
        app = create_app(self.root, provider_factory=self.provider_factory)
        self.client = self.enterContext(TestClient(app, base_url="http://127.0.0.1:8765"))

    def graph(self):
        response = self.client.get("/api/graph")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.provider_factory.assert_not_called()
        return response.json()

    def test_empty_and_pending_without_a_published_snapshot(self):
        empty = self.graph()
        self.assertEqual(empty, {
            "snapshot_id": None, "candidate_snapshot_id": None, "generation_id": None,
            "corpus_update_pending": False, "coverage": None,
            "counts": {"documents": 0, "sections": 0, "chunks": 0, "duplicates": 0},
            "areas": [], "nodes": [], "edges": [],
        })
        self.assertFalse((self.root / DATABASE_PATH).parent.exists())
        candidate = self.store.apply_bundle(fixture_bundle(fixture_document()))
        database = (self.root / DATABASE_PATH).read_bytes()
        self.assertEqual(self.graph(), {
            **empty, "candidate_snapshot_id": candidate["snapshot_id"], "corpus_update_pending": True,
        })
        self.assertEqual((self.root / DATABASE_PATH).read_bytes(), database)

    def test_pending_replacement_uses_serving_version_until_publication(self):
        original = fixture_document()
        candidate = self.store.apply_bundle(fixture_bundle(original))
        self.store.publish_index_generation(candidate, "1" * 32)
        serving = self.graph()
        self.assertEqual(serving["snapshot_id"], candidate["snapshot_id"])
        self.assertEqual(serving["generation_id"], "1" * 32)

        revised = fixture_document(version="v2", content="Updated directions.", title="Updated guide")
        replacement = self.store.apply_bundle(fixture_bundle(revised), replace_document_id="guide")
        self.assertEqual(self.store.documents(), [revised.metadata])
        self.assertEqual(self.graph(), {
            **serving, "candidate_snapshot_id": replacement["snapshot_id"], "corpus_update_pending": True,
        })

        self.store.publish_index_generation(replacement, "2" * 32)
        updated = self.graph()
        self.assertEqual(updated["snapshot_id"], updated["candidate_snapshot_id"])
        self.assertEqual(updated["generation_id"], "2" * 32)
        self.assertFalse(updated["corpus_update_pending"])
        self.assertEqual({node["version"] for node in updated["nodes"]}, {"v2"})
        self.assertIn(revised.chunks[0]["chunk_id"], {node["id"] for node in updated["nodes"]})
        self.assertNotIn(original.chunks[0]["chunk_id"], {node["id"] for node in updated["nodes"]})

    def test_approved_metadata_and_exact_relations(self):
        bundle = load_bundle(PROJECT_ROOT, "initial")
        candidate = self.store.apply_bundle(bundle)
        self.store.publish_index_generation(candidate, "3" * 32)
        graph = self.graph()

        self.assertEqual(graph["counts"], {"documents": 12, "sections": 225, "chunks": 221, "duplicates": 1})
        self.assertEqual({area["id"]: area["documents"] for area in graph["areas"]},
                         {"getting-started": 3, "guides": 1, "reference": 2, "user-guide": 6})
        self.assertIsNone(graph["coverage"])
        self.assertEqual(graph, self.graph())
        self.assertTrue(all("text" not in node for node in graph["nodes"]))

        nodes = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual(len(nodes), len(graph["nodes"]))
        for edge in graph["edges"]:
            self.assertIn(edge["source"], nodes)
            self.assertIn(edge["target"], nodes)
        contains = {edge["target"]: edge["source"] for edge in graph["edges"] if edge["kind"] == "contains"}
        self.assertEqual(set(contains), {identifier for identifier, node in nodes.items() if node["kind"] != "document"})
        chunks = {chunk["chunk_id"]: chunk for document in bundle.documents for chunk in document.chunks}
        for identifier, node in nodes.items():
            if node["kind"] == "chunk":
                chunk = chunks[identifier]
                self.assertEqual(node["source_locator"], chunk["source_locator"])
                self.assertEqual(node["version"], chunk["version"])
                self.assertEqual(node["section_path"], chunk["section_path"])
                self.assertEqual(node["token_estimate"], chunk["token_estimate"])
                self.assertEqual(nodes[contains[identifier]]["section_path"], chunk["section_path"])
            elif node["kind"] == "section":
                self.assertEqual(nodes[contains[identifier]]["section_path"], node["section_path"][:-1])

        documents = {document.metadata["document_id"]: document.metadata for document in bundle.documents}
        self.assertEqual(
            {(node["document_id"], node["version"], node["source_locator"]) for node in nodes.values()
             if node["kind"] == "document"},
            {(doc["document_id"], doc["version"], doc["source_uri"]) for doc in documents.values()},
        )
        self.assertEqual(
            {(node["document_id"], tuple(node["section_path"]), node["source_locator"]) for node in nodes.values()
             if node["kind"] == "section"},
            {(doc["document_id"], tuple(section["section_path"]), f"{doc['source_uri']}#L{section['heading_line']}")
             for doc in documents.values() for section in doc["section_tree"]},
        )
        duplicate_edges = [edge for edge in graph["edges"] if edge["kind"] == "duplicate"]
        expected_duplicates = {
            chunk["chunk_id"]: chunk["duplicate_of"] for chunk in self.store.serving_corpus()[2]
            if chunk["duplicate_of"]
        }
        self.assertEqual({edge["source"]: edge["target"] for edge in duplicate_edges}, expected_duplicates)
        for edge in duplicate_edges:
            self.assertEqual(chunks[edge["source"]]["text"], chunks[edge["target"]]["text"])

    def test_repeated_headings_use_their_own_locations(self):
        raw = b"Intro.\n\n# Guide\n\n## Detail\nFirst.\n\n## Detail\nSecond.\n"
        inventory = {
            "commit": "a" * 40, "tag": "v1", "retrieved_at": "2026-12-29",
            "license": "MIT", "license_blob_sha": "b" * 40,
        }
        document = {
            "document_id": "guide", "title": "Guide", "upstream_path": DOCS_PREFIX + "guide.md",
            "raw_path": "raw/guide.md", "blob_sha": "c" * 40,
        }
        directory = Path("corpus")
        output = render_outputs(directory, inventory, [document], lambda _: raw)
        documents = output[directory / "manifest.jsonl"].splitlines()
        metadata = json.loads(documents[0])
        chunks = tuple(json.loads(line) for line in output[directory / "chunks.jsonl"].splitlines())
        prepared = DocumentInput(metadata, raw, output[directory / "normalized/guide.md"], chunks)
        candidate = self.store.apply_bundle(fixture_bundle(prepared))
        self.store.publish_index_generation(candidate, "4" * 32)
        graph = self.graph()
        nodes = {node["id"]: node for node in graph["nodes"]}
        parents = {edge["target"]: nodes[edge["source"]] for edge in graph["edges"] if edge["kind"] == "contains"}
        self.assertEqual(graph["areas"], [{"id": "general", "label": "Общее", "documents": 1}])
        self.assertEqual([parents[chunk["chunk_id"]]["source_locator"].split("#")[-1] for chunk in chunks],
                         ["L1-L1", "L5", "L8"])
        self.assertEqual(parents[parents[chunks[1]["chunk_id"]]["id"]]["source_locator"].split("#")[-1], "L3")
