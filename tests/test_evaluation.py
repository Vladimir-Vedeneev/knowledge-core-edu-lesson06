import unittest
from collections import Counter
from pathlib import Path

from test_public_corpus import CORPUS, read_jsonl


class EvaluationTest(unittest.TestCase):
    def test_question_set_matches_pinned_corpus(self):
        questions = read_jsonl(Path("evaluation/RAG-01/questions.jsonl"))
        chunks = {chunk["chunk_id"]: chunk for chunk in read_jsonl(CORPUS / "chunks.jsonl")}
        self.assertTrue(8 <= len(questions) <= 10)
        self.assertEqual(len({question["question_id"] for question in questions}), len(questions))
        self.assertEqual(len({question["question"] for question in questions}), len(questions))
        required = {"direct", "paraphrase", "exact_error", "topic_code", "conditions", "exception", "unknown"}
        self.assertTrue(required <= Counter(question["category"] for question in questions).keys())

        for question in questions:
            with self.subTest(question_id=question["question_id"]):
                self.assertTrue(question["question"].strip())
                self.assertTrue(question["rationale"].strip())
                if question["category"] == "unknown":
                    self.assertEqual(question["answerability"], "unknown")
                    self.assertEqual(question["expected_sources"], [])
                    self.assertIsNone(question["expected_fact"])
                    continue

                self.assertEqual(question["answerability"], "answerable")
                self.assertTrue(question["expected_fact"].strip())
                self.assertTrue(question["expected_sources"])
                for source in question["expected_sources"]:
                    chunk = chunks[source["chunk_id"]]
                    self.assertEqual(source["document_id"], chunk["document_id"])
                    self.assertEqual(source["section_path"], chunk["section_path"])
