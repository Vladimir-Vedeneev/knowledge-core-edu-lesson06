import json
import re
import unittest
from pathlib import Path

from scripts.prepare_corpus import CORPUS, file_bytes, safe_path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIVATE_REFERENCE = re.compile(r"_private_corporate|(?:data|storage)[/\\]corporate[/\\]", re.I)
CREDENTIAL = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|sk-[A-Za-z0-9_-]{20,}"
    r"|(?:gh[pousr]_\w{30,}|github_pat_\w{30,})"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}"
    r"|AIza[A-Za-z0-9_-]{35}"
    r"|xox[baprs]-[A-Za-z0-9-]{20,}"
    r"|[0-9]{7,12}:[A-Za-z0-9_-]{30,}"
    r"|[A-Za-z0-9_-]{24}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,}"
    r"|\b(?:[A-Z0-9_]*(?:_KEY|_TOKEN|_PASSWORD|_SECRET)|password|api[_ -]?key)"
    r"[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9._/+\-=]{12,}"
)
PLACEHOLDER = re.compile(r"(?:your[_ -]|example|xxxx|placeholder|\.{3}|\$\{)", re.I)


def read_jsonl(path):
    contents = file_bytes(PROJECT_ROOT, path).decode("utf-8")
    return [json.loads(line) for line in contents.splitlines()]


class PublicCorpusTest(unittest.TestCase):
    def scan(self, label, text):
        findings = []
        for number, line in enumerate(text.splitlines(), 1):
            if PRIVATE_REFERENCE.search(line):
                findings.append(f"{label}:{number} private path")
            for match in CREDENTIAL.finditer(line):
                if not PLACEHOLDER.search(match.group()):
                    findings.append(f"{label}:{number} credential-like text")
        return findings

    def test_allowlisted_files_and_chunk_text(self):
        inventory = json.loads(file_bytes(PROJECT_ROOT, CORPUS / "sources.json"))
        manifest = read_jsonl(CORPUS / "manifest.jsonl")
        chunks = read_jsonl(CORPUS / "chunks.jsonl")
        originals = {doc["raw_path"] for doc in inventory["documents"]}
        self.assertEqual(originals, {doc["raw_path"] for doc in manifest})
        filenames = {
            "raw": originals | {inventory["license_path"]},
            "normalized": {doc["normalized_path"] for doc in manifest},
        }
        findings = []
        for folder, expected in filenames.items():
            directory = safe_path(PROJECT_ROOT, CORPUS / folder)
            entries = list(directory.iterdir())
            self.assertEqual({f"{folder}/{path.name}" for path in entries}, expected)
            for path in entries:
                name = f"{folder}/{path.name}"
                contents = file_bytes(PROJECT_ROOT, CORPUS / name).decode("utf-8")
                findings.extend(self.scan(name, contents))
        self.assertTrue(chunks)
        for chunk in chunks:
            findings.extend(self.scan(chunk["chunk_id"], chunk["text"]))
        self.assertEqual(findings, [], "Review candidate locations without logging their contents.")
