import json
import math
import unittest
from pathlib import Path

from knowledge_core.retrieval import BM25Index, fuse, tokenize


class BM25Test(unittest.TestCase):
    def test_normalization_preserves_technical_terms(self):
        tokens = tokenize(
            r"`/Model`, /v1/chat/completions. ~/<folder> ~/code ./config/.env "
            r"C:\Users\Agent\config.yaml state.db --no-restart -c HTTP ERR_RATE_LIMIT "
            "(Ёж ４２９) `~/.bashrc`"
        )
        self.assertEqual(tokens, [
            "/model", "/v1/chat/completions", "folder", "~/code", "./config/.env",
            "c:\\users\\agent\\config.yaml", "state.db", "--no-restart", "-c", "http",
            "err_rate_limit", "ёж", "429", "~/.bashrc",
        ])

    def test_scores_use_document_frequency_term_frequency_and_length(self):
        index = BM25Index.from_chunks([
            {"chunk_id": "short", "text": "429 cause"},
            {"chunk_id": "long", "text": "429 429 cause retry extra words"},
            {"chunk_id": "other", "text": "cause retry"},
        ])
        results = index.search("429 cause 429")
        self.assertEqual([hit["chunk_id"] for hit in results], ["short", "long", "other"])
        self.assertEqual([hit["rank"] for hit in results], [1, 2, 3])
        idf_error = math.log(1 + 1.5 / 2.5)
        idf_cause = math.log(1 + 0.5 / 3.5)
        short_penalty = 1.2 * (0.25 + 0.75 * 2 / (10 / 3))
        long_penalty = 1.2 * (0.25 + 0.75 * 6 / (10 / 3))
        expected_short = (idf_error + idf_cause) * 2.2 / (1 + short_penalty)
        expected_long = idf_error * 4.4 / (2 + long_penalty) + idf_cause * 2.2 / (1 + long_penalty)
        expected_other = idf_cause * 2.2 / (1 + short_penalty)
        for hit, expected in zip(results, [expected_short, expected_long, expected_other], strict=True):
            self.assertAlmostEqual(hit["score"], expected)

    def test_exact_commands_and_codes_rank_real_corpus_chunks(self):
        path = Path(__file__).resolve().parents[1] / "data" / "educational" / "chunks.jsonl"
        with path.open(encoding="utf-8") as source:
            index = BM25Index.from_chunks(json.loads(line) for line in source)
        cases = [
            ("hermes --continue -c", "quickstart:d8778557d325:0015", 1),
            ("HTTP 429 quota retry", "credential-pools:d8778557d325:0008", 3),
            ("hermes sessions prune state.db", "session-storage-recovery:d8778557d325:0004", 1),
            ("/mnt/c WSL2 filesystem repositories", "windows-wsl-quickstart:d8778557d325:0009", 1),
        ]
        for query, expected_id, limit in cases:
            with self.subTest(query=query):
                self.assertIn(expected_id, [hit["chunk_id"] for hit in index.search(query, top=limit)])

    def test_json_round_trip_empty_hits_and_stable_ties(self):
        index = BM25Index.from_chunks([
            {"chunk_id": "b", "text": "CLI /model"},
            {"chunk_id": "a", "text": "CLI /model"},
            {"chunk_id": "empty", "text": ""},
        ])
        payload = json.loads(json.dumps(index.to_payload()))
        restored = BM25Index.from_payload(payload)
        self.assertEqual(restored.to_payload(), payload)
        self.assertEqual(restored.search("CLI /model"), index.search("CLI /model"))
        self.assertEqual([hit["chunk_id"] for hit in restored.search("/model")], ["a", "b"])
        self.assertEqual(restored.search("/models"), [])
        self.assertEqual(restored.search(""), [])
        self.assertEqual(restored.search("/model", top=0), [])
        self.assertEqual(BM25Index.from_chunks([]).search("CLI"), [])

    def test_inconsistent_index_payload_is_rejected(self):
        valid = {"format_version": 1, "document_lengths": {"a": 1}, "postings": {"cli": {"a": 1}}}
        invalid = [
            {**valid, "format_version": 2},
            {**valid, "document_lengths": {"a": 2}},
            {**valid, "postings": {"cli": {"unknown": 1}}},
            {**valid, "postings": {"cli": {"a": True}}},
        ]
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                BM25Index.from_payload(payload)


class FuseTest(unittest.TestCase):
    def test_fusion_uses_best_rank_only_and_resolves_ties_by_id(self):
        chunks = {
            "canonical": {"token_estimate": 4},
            "duplicate": {"duplicate_of": "canonical", "token_estimate": 4},
            "a": {"token_estimate": 7},
            "z": {"token_estimate": 3},
        }
        vector = [
            {"chunk_id": "duplicate", "rank": 3, "score": -1000},
            {"chunk_id": "z", "rank": 2, "score": 9000},
            {"chunk_id": "canonical", "rank": 1, "score": -10},
        ]
        bm25 = [
            {"chunk_id": "duplicate", "rank": 1, "score": 1},
            {"chunk_id": "a", "rank": 2, "score": 10000000},
        ]
        result = fuse(vector, bm25, chunks)
        self.assertEqual([hit["chunk_id"] for hit in result], ["canonical", "a", "z"])
        self.assertEqual([hit["rank"] for hit in result], [1, 2, 3])
        self.assertEqual(result[0]["channel_ranks"], {"vector": 1, "bm25": 1})
        self.assertEqual(result[1]["channel_ranks"], {"bm25": 2})
        self.assertAlmostEqual(result[0]["score"], 2 / 61)
        self.assertAlmostEqual(result[1]["score"], 1 / 62)
        self.assertEqual(result[1]["score"], result[2]["score"])

    def test_budget_skips_oversized_and_inactive_chunks(self):
        chunks = {
            "large": {"token_estimate": 100},
            "small": {"duplicate_of": "inactive", "token_estimate": 2},
            "tiny": {"token_estimate": 1},
        }
        hits = [
            {"chunk_id": chunk_id, "rank": rank}
            for rank, chunk_id in enumerate(["inactive", "large", "small", "tiny"], start=1)
        ]
        self.assertEqual(fuse(hits, [], chunks, token_budget=3), [
            {"chunk_id": "small", "score": 1 / 63, "rank": 1, "channel_ranks": {"vector": 3}, "token_estimate": 2},
            {"chunk_id": "tiny", "score": 1 / 64, "rank": 2, "channel_ranks": {"vector": 4}, "token_estimate": 1},
        ])
        self.assertEqual(len(fuse(hits, [], chunks, token_budget=3, top=1)), 1)
        self.assertEqual(fuse(hits, [], chunks, token_budget=0), [])
        self.assertEqual(fuse([], [], chunks), [])
