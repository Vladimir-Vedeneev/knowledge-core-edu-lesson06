import json
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.prepare_corpus import (
    CORPUS,
    DOCS_BASE,
    DOCS_PREFIX,
    LICENSE_PATH,
    MAX_TOKENS,
    REPOSITORY,
    build_outputs,
    git_blob_sha,
    line_text,
    normalize,
    section_chunks,
    sections,
    sha256,
    sync_outputs,
    token_estimate,
)


class CorpusFixtureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.corpus = self.root / CORPUS
        (self.corpus / "raw").mkdir(parents=True)
        license_bytes = b"MIT License\nFixture notice\n"
        (self.corpus / LICENSE_PATH).write_bytes(license_bytes)
        self.inventory = {
            "repository": REPOSITORY,
            "tag": "v1.0.0",
            "commit": "0123456789abcdef" * 2 + "01234567",
            "retrieved_at": "2026-01-01T12:00:00Z",
            "license": "MIT",
            "license_path": LICENSE_PATH,
            "license_blob_sha": git_blob_sha(license_bytes),
            "official_docs_base": DOCS_BASE,
            "documents": [],
        }

    def add_document(self, document_id, text, extension="md"):
        filename = f"{document_id}.{extension}"
        relative = f"raw/{filename}"
        content = text.encode("utf-8")
        (self.corpus / relative).write_bytes(content)
        self.inventory["documents"].append({
            "document_id": document_id,
            "title": document_id.capitalize(),
            "upstream_path": DOCS_PREFIX + "getting-started/" + filename,
            "raw_path": relative,
            "blob_sha": git_blob_sha(content),
        })

    def write_inventory(self):
        (self.corpus / "sources.json").write_text(json.dumps(self.inventory), encoding="utf-8")

    def rows(self, outputs, filename):
        return [json.loads(line) for line in outputs[CORPUS / filename].splitlines()]

    def test_reproducibility_provenance_and_duplicate_detection(self):
        self.add_document("second", "# Second\n\nShared guidance.\n")
        original = "---\r\ntitle: First\r\n---\r\n# First\r\n\r\nShared guidance.\r\n"
        self.add_document("first", original)
        self.write_inventory()
        outputs = build_outputs(self.root)
        self.inventory["documents"].reverse()
        self.write_inventory()
        self.assertEqual(outputs, build_outputs(self.root))

        first, second = self.rows(outputs, "manifest.jsonl")
        self.assertEqual((first["document_id"], second["document_id"]), ("first", "second"))
        self.assertEqual(first["raw_sha256"], sha256(original.encode()))
        normalized = outputs[CORPUS / first["normalized_path"]]
        self.assertEqual(normalized, b"# First\n\nShared guidance.\n")
        self.assertEqual(first["normalized_sha256"], sha256(normalized))
        self.assertEqual(first["section_tree"], [{"section_path": ["First"], "heading_line": 4}])
        self.assertEqual(first["license_path"], LICENSE_PATH)
        self.assertEqual(first["chunk_count"], 1)

        initial, duplicate = self.rows(outputs, "chunks.jsonl")
        self.assertEqual(initial["chunk_id"], "first:0123456789ab:0001")
        self.assertEqual(initial["section_path"], ["First"])
        self.assertEqual(initial["source_locator"], first["source_uri"] + "#L6-L6")
        self.assertIn("/blob/" + self.inventory["commit"] + "/", initial["source_uri"])
        self.assertEqual(initial["text_hash"], sha256(initial["text"].encode()))
        self.assertEqual(initial["token_estimate"], 4)
        self.assertIsNone(initial["duplicate_of"])
        self.assertEqual(duplicate["duplicate_of"], initial["chunk_id"])

    def test_check_compares_bytes_and_cannot_create_or_repair_outputs(self):
        self.add_document("first", "# First\n\nUse this procedure.\n")
        self.write_inventory()
        outputs = build_outputs(self.root)
        with self.assertRaisesRegex(ValueError, "Outputs differ"):
            sync_outputs(self.root, outputs, check=True)
        self.assertFalse((self.corpus / "normalized").exists())

        sync_outputs(self.root, outputs, check=False)
        sync_outputs(self.root, outputs, check=True)
        manifest = self.corpus / "manifest.jsonl"
        manifest.write_bytes(manifest.read_bytes().replace(b"\n", b"\r\n"))
        changed = manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, "manifest.jsonl"):
            sync_outputs(self.root, outputs, check=True)
        self.assertEqual(manifest.read_bytes(), changed)

        sync_outputs(self.root, outputs, check=False)
        sync_outputs(self.root, outputs, check=True)
        unexpected = self.corpus / "normalized" / "unexpected.md"
        unexpected.write_bytes(b"keep me")
        with self.assertRaisesRegex(ValueError, "Unexpected entries"):
            sync_outputs(self.root, outputs, check=False)
        self.assertEqual(unexpected.read_bytes(), b"keep me")

    def test_rejects_invalid_paths_and_duplicate_documents(self):
        self.add_document("first", "# First\n\nHelp.\n")
        entry = self.inventory["documents"][0]
        for path in ("raw/../document.md", "../document.md", r"raw\document.md", "C:/document.md"):
            with self.subTest(path=path):
                entry["raw_path"] = path
                self.write_inventory()
                with self.assertRaisesRegex(ValueError, "Invalid.+raw_path"):
                    build_outputs(self.root)
        entry["raw_path"] = "raw/first.md"
        self.inventory["documents"].append(entry.copy())
        self.write_inventory()
        with self.assertRaisesRegex(ValueError, "Duplicate document document_id"):
            build_outputs(self.root)

    def test_rejects_changed_documents_and_license(self):
        self.add_document("first", "# First\n\nHelp.\n")
        self.write_inventory()
        output = build_outputs(self.root)
        sync_outputs(self.root, output, check=False)
        document = self.corpus / "raw/first.md"
        document.write_bytes(b"modified\n")
        with self.assertRaisesRegex(ValueError, "Git blob mismatch: raw/first.md"):
            build_outputs(self.root)
        self.assertEqual((self.corpus / "chunks.jsonl").read_bytes(), output[CORPUS / "chunks.jsonl"])
        (self.corpus / LICENSE_PATH).write_bytes(b"modified\n")
        with self.assertRaisesRegex(ValueError, "Git blob mismatch: raw/LICENSE"):
            build_outputs(self.root)

    def test_rejects_filesystem_aliases_before_reading(self):
        self.add_document("first", "# First\n\nHelp.\n")
        self.write_inventory()
        lstat = Path.lstat
        read_bytes = Path.read_bytes
        for target, mode, attributes, links, message in (
            ("raw/first.md", stat.S_IFLNK, 0, 1, "Links and reparse points"),
            ("raw", stat.S_IFDIR, stat.FILE_ATTRIBUTE_REPARSE_POINT, 1, "Links and reparse points"),
            ("raw/first.md", stat.S_IFREG, 0, 2, "Hard-linked files"),
        ):
            suspect = self.corpus / target
            alias = SimpleNamespace(st_mode=mode, st_file_attributes=attributes, st_nlink=links)

            def stat_path(path):
                return alias if path == suspect else lstat(path)

            def read_path(path):
                self.assertFalse(path == suspect or suspect in path.parents)
                return read_bytes(path)

            with self.subTest(target=target, mode=mode, attributes=attributes):
                with patch.object(Path, "lstat", stat_path), patch.object(Path, "read_bytes", read_path):
                    with self.assertRaisesRegex(ValueError, message):
                        build_outputs(self.root)


class MarkdownTests(unittest.TestCase):
    def normalize(self, text, filename="guide.md"):
        upstream = DOCS_PREFIX + "getting-started/" + filename
        uri = f"https://github.com/{REPOSITORY}/blob/pinned/{upstream}"
        return normalize(text.encode("utf-8"), uri, upstream)

    def test_preserves_protected_blocks_and_rewrites_links_outside_code(self):
        source = """# Guide

<!-- build directive -->
## Setup [#setup]

See [`reference`](../reference/help.mdx#filters), [image](/img/example.png), and [same](#setup).
Keep `[fake](./record.md)` literal.

[spec]: ./reference.md "Spec"

:::warning[On first startup]
### This heading belongs inside the warning
Only run these steps if the feature is enabled:

1. First step

2. Restart using:

   ```sh
   # This heading is literal code
   printf '[literal](./not-a-link.md)'
   ```
:::

| Setting | Value |
|---|---|
| Flag | `on` |
"""
        lines = self.normalize(source)
        normalized = line_text(lines)
        self.assertNotIn("build directive", normalized)
        self.assertIn("https://hermesagent.com/img/example.png", normalized)
        self.assertIn("blob/pinned/apps/docs/content/en/reference/help.mdx#filters", normalized)
        self.assertIn('getting-started/reference.md "Spec"', normalized)
        self.assertIn("[same](#setup)", normalized)
        self.assertIn("`[fake](./record.md)`", normalized)
        self.assertIn("printf '[literal](./not-a-link.md)'", normalized)
        self.assertIn("## Setup [#setup]", normalized)

        _, setup = sections(lines, "Guide")
        self.assertEqual(setup.path, ["Guide", "Setup"])
        chunks = section_chunks(setup)
        self.assertEqual(len(chunks), 1)
        chunk = line_text(chunks[0])
        self.assertIn("Only run these steps if the feature is enabled:\n\n1. First step", chunk)
        self.assertIn("| Setting | Value |\n|---|---|\n| Flag | `on` |", chunk)

    def test_converts_mdx_video_wrapper_to_link_with_original_line_range(self):
        lines = self.normalize(
            "# Quickstart\n\n<div style={{position: 'relative'}}>\n"
            '  <iframe\n    src="https://video.example/embed/1"\n    title="Demo"\n'
            "  ></iframe>\n</div>\n",
            "quickstart.mdx",
        )
        chunk = section_chunks(sections(lines, "Quickstart")[0])[0]
        self.assertEqual(line_text(chunk), "[Demo](https://video.example/embed/1)")
        self.assertEqual((chunk[0].start, chunk[-1].end), (3, 8))

    def test_chunks_keep_large_tables_and_procedures_intact(self):
        paragraph = "The application keeps sessions short. " * 19
        caption = "Use these defaults:"
        table = "| Name | Purpose |\n|---|---|\n" + "\n".join(
            f"| Option {number} | Describes the setting and all supported fallback values |"
            for number in range(45)
        )
        steps = "Run only after backup:\n\n1. Update the settings.\n\n2. Restart the application."
        text = "\n\n".join(["# Guide", paragraph, paragraph, caption + "\n\n" + table, steps])
        section = sections(self.normalize(text), "Guide")[0]
        chunks = [line_text(chunk) for chunk in section_chunks(section)]
        oversized = [chunk for chunk in chunks if token_estimate(chunk) > MAX_TOKENS]
        self.assertEqual(oversized, [caption + "\n\n" + table])
        self.assertIn(steps, chunks)

    def test_unclosed_fence_aborts_preparation(self):
        with self.assertRaisesRegex(ValueError, "Unclosed code fence"):
            self.normalize("# Guide\n\n```bash\nhermes doctor\n")


if __name__ == "__main__":
    unittest.main()
