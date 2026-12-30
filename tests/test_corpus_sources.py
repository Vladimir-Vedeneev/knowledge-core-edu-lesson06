import json
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from knowledge_core.corpus_sources import REGISTRY, CorpusSourceError, load_bundle
from scripts.prepare_corpus import (
    CORPUS,
    DOCS_BASE,
    DOCS_PREFIX,
    LICENSE_PATH,
    REPOSITORY,
    build_outputs,
    git_blob_sha,
    sha256,
    sync_outputs,
)


class BundleSourceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.bundle_id = "approved-docs"
        self.corpus = CORPUS / "imports" / self.bundle_id
        self.document = b"---\ntitle: Guide\n---\n# Guide\n\nUse this procedure.\n"
        self.license = (
            b'MIT License\n\nPermission is hereby granted.\n\nTHE SOFTWARE IS PROVIDED "AS IS".\n'
        )
        self.raw_relative = "raw/guide.mdx"
        self.upstream_path = DOCS_PREFIX + "getting-started/guide.mdx"
        self.inventory = {
            "repository": REPOSITORY,
            "tag": "v1.0.0",
            "commit": "0123456789abcdef" * 2 + "01234567",
            "retrieved_at": "2026-01-01T00:00:00Z",
            "license": "MIT",
            "license_path": LICENSE_PATH,
            "license_blob_sha": git_blob_sha(self.license),
            "license_sha256": sha256(self.license),
            "official_docs_base": DOCS_BASE,
            "documents": [{
                "document_id": "guide",
                "title": "Guide",
                "upstream_path": self.upstream_path,
                "raw_path": self.raw_relative,
                "blob_sha": git_blob_sha(self.document),
                "raw_sha256": sha256(self.document),
            }],
        }
        (self.root / self.corpus / "raw").mkdir(parents=True)
        (self.root / self.corpus / LICENSE_PATH).write_bytes(self.license)
        self.raw_path = self.root / self.corpus / self.raw_relative
        self.raw_path.write_bytes(self.document)
        self.approve()

    def approve(self, content=None):
        if content is None:
            content = json.dumps(self.inventory).encode("utf-8")
        (self.root / self.corpus / "sources.json").write_bytes(content)
        (self.root / REGISTRY).write_text(json.dumps({
            "schema": 1,
            "bundles": {self.bundle_id: {"inventory_sha256": sha256(content)}},
        }), encoding="utf-8")

    def rejected(self, reason, bundle_id=None):
        with self.assertRaises(CorpusSourceError) as captured:
            load_bundle(self.root, self.bundle_id if bundle_id is None else bundle_id)
        self.assertEqual(captured.exception.reason, reason)
        return str(captured.exception)

    def set_content(self, content):
        self.raw_path.write_bytes(content)
        self.inventory["documents"][0].update(blob_sha=git_blob_sha(content), raw_sha256=sha256(content))
        self.approve()

    def test_approved_bundle_preserves_provenance_and_reads_only_named_paths(self):
        read_bytes = Path.read_bytes
        read_paths = []
        allowed = {self.root / REGISTRY, self.root / self.corpus / "sources.json",
                   self.root / self.corpus / LICENSE_PATH, self.raw_path}

        def record_read(path):
            self.assertIn(path, allowed)
            read_paths.append(path)
            return read_bytes(path)

        with (
            patch.object(Path, "read_bytes", record_read),
            patch.object(Path, "iterdir", side_effect=AssertionError("Directory traversal")),
            patch.object(Path, "write_bytes", side_effect=AssertionError("File write")),
            patch.object(Path, "mkdir", side_effect=AssertionError("Directory write")),
        ):
            bundle = load_bundle(self.root, self.bundle_id)
        self.assertCountEqual(read_paths, allowed)
        self.assertEqual(bundle.bundle_id, self.bundle_id)
        self.assertEqual(bundle.license_bytes, self.license)
        document, = bundle.documents
        self.assertEqual(document.raw, self.document)
        self.assertEqual(document.normalized, b"# Guide\n\nUse this procedure.\n")
        self.assertEqual(document.metadata["raw_sha256"], sha256(self.document))
        self.assertEqual(document.metadata["normalized_sha256"], sha256(document.normalized))
        self.assertEqual(document.metadata["version"], self.inventory["tag"])
        self.assertEqual(document.metadata["access_scope"], "public")
        self.assertEqual(document.metadata["license"], "MIT")
        chunk, = document.chunks
        self.assertEqual(chunk["section_path"], ["Guide"])
        self.assertEqual(chunk["source_locator"], document.metadata["source_uri"] + "#L6-L6")
        self.assertTrue(chunk["source_uri"].endswith(self.inventory["commit"] + "/" + self.upstream_path))
        self.assertFalse((self.root / self.corpus / "normalized").exists())

    def test_invalid_or_unapproved_id_cannot_read_a_bundle(self):
        for bundle_id in ("../outside", "C:/other", "_private_corporate", "con", "A", "x" * 65):
            with self.subTest(bundle_id=bundle_id):
                with patch.object(Path, "lstat", side_effect=AssertionError("Filesystem access")):
                    self.rejected("invalid_bundle_id", bundle_id)

        read_bytes = Path.read_bytes

        def only_registry(path):
            self.assertEqual(path, self.root / REGISTRY)
            return read_bytes(path)

        with patch.object(Path, "read_bytes", only_registry):
            self.rejected("unapproved_bundle", "unknown")

    def test_rejects_unknown_provenance_and_prohibited_paths_before_content_reads(self):
        read_bytes = Path.read_bytes
        lstat = Path.lstat

        def only_registry_and_inventory(path):
            self.assertIn(path, {self.root / REGISTRY, self.root / self.corpus / "sources.json"})
            return read_bytes(path)

        def forbid_private_stat(path):
            self.assertNotIn("_private_corporate", str(path).casefold())
            return lstat(path)

        doc = self.inventory["documents"][0]
        for target, name, value, reason in (
            (self.inventory, "repository", "other/project", "invalid_source"),
            (self.inventory, "official_docs_base", "https://example.invalid/", "invalid_source"),
            (self.inventory, "license_path", "../../_private_corporate/LICENSE", "unsafe_path"),
            (doc, "raw_path", "raw/../../_private_corporate/guide.mdx", "invalid_inventory"),
            (doc, "raw_path", "raw/nul.mdx", "unsafe_path"),
            (doc, "raw_path", "raw/nested/guide.mdx", "unsafe_path"),
            (doc, "raw_path", "raw/guide.pdf", "invalid_inventory"),
            (doc, "raw_path", r"raw\guide.mdx", "invalid_inventory"),
            (doc, "upstream_path", "https://example.invalid/guide.mdx", "invalid_inventory"),
            (doc, "upstream_path", DOCS_PREFIX + "../private/guide.mdx", "invalid_inventory"),
            (doc, "title", "Local data%2fcorporate%2fguide.mdx", "prohibited_content"),
        ):
            with self.subTest(field=name, value=value):
                previous = target[name]
                target[name] = value
                self.approve()
                with patch.object(Path, "read_bytes", only_registry_and_inventory), patch.object(
                    Path, "lstat", forbid_private_stat
                ):
                    self.rejected(reason)
                target[name] = previous

    def test_rejects_filesystem_aliases_before_opening_sources(self):
        read_bytes = Path.read_bytes
        lstat = Path.lstat
        for relative, mode, attributes, links in (
            (self.corpus / self.raw_relative, stat.S_IFLNK, 0, 1),
            (self.corpus, stat.S_IFDIR, stat.FILE_ATTRIBUTE_REPARSE_POINT, 1),
            (self.corpus / self.raw_relative, stat.S_IFREG, 0, 2),
            (REGISTRY, stat.S_IFREG, 0, 2),
        ):
            aliased = self.root / relative
            alias = SimpleNamespace(st_mode=mode, st_file_attributes=attributes, st_nlink=links)

            def path_stat(path):
                if path == aliased:
                    return alias
                self.assertNotIn(aliased, path.parents)
                return lstat(path)

            def checked_read(path):
                self.assertNotEqual(path, aliased)
                self.assertNotIn(aliased, path.parents)
                return read_bytes(path)

            with self.subTest(relative=relative, attributes=attributes, links=links):
                with patch.object(Path, "lstat", path_stat), patch.object(Path, "read_bytes", checked_read):
                    self.rejected("unsafe_path")

    def test_rejects_private_and_aliased_project_roots_before_filesystem_access(self):
        for relative in ("_PrIvAtE_cOrPoRaTe", "_private_corporate. ", "_PRIVA~1", "other/.."):
            with self.subTest(relative=relative), patch.object(
                Path, "lstat", side_effect=AssertionError("Filesystem access")
            ):
                with self.assertRaises(CorpusSourceError) as captured:
                    load_bundle(self.root / relative, self.bundle_id)
                self.assertEqual(captured.exception.reason, "unsafe_path")

    def test_checks_approval_inventory_and_separate_document_and_license_hashes(self):
        path = self.root / self.corpus / "sources.json"
        path.write_bytes(path.read_bytes() + b" ")
        self.rejected("checksum_mismatch")
        self.approve()

        self.raw_path.write_bytes(self.document + b"Modified.")
        self.rejected("checksum_mismatch")
        self.raw_path.write_bytes(self.document)
        self.inventory["documents"][0]["raw_sha256"] = "0" * 64
        self.approve()
        self.rejected("checksum_mismatch")

        self.inventory["documents"][0]["raw_sha256"] = sha256(self.document)
        self.inventory["license_sha256"] = "0" * 64
        self.approve()
        self.rejected("checksum_mismatch")

    def test_rejects_duplicate_json_properties_and_missing_sha256(self):
        inventory_bytes = (self.root / self.corpus / "sources.json").read_bytes()
        self.approve(b'{"tag":"v0.0.1",' + inventory_bytes[1:])
        self.rejected("invalid_inventory")
        self.inventory["documents"][0].pop("raw_sha256")
        self.approve()
        self.rejected("invalid_inventory")
        (self.root / REGISTRY).write_bytes(b'{"schema":1,"schema":1,"bundles":{}}')
        self.rejected("invalid_registry")

    def test_rejects_malformed_markdown_even_with_approved_hashes(self):
        for invalid in (b"\xff", b"\0", b" \n", b"---\nmissing close", b"# Guide\n\n```sh\necho test"):
            with self.subTest(invalid=invalid):
                self.set_content(invalid)
                self.rejected("invalid_markdown")

    def test_reports_secret_and_private_reference_without_echoing_values(self):
        for literal in (
            b"OPENAI_API_KEY=" + b"sk-" + b"A1b2C3d4E5f6G7h8I9j0K",
            b"password: SecretExample42!",
            b"See notes at %5fprivate_corporate%2fguide.md.",
            b"[Notes](file:///C:/restricted/guide.md)",
        ):
            with self.subTest(kind=literal.split(b" ")[0]):
                self.set_content(b"# Guide\n\n" + literal)
                message = self.rejected("prohibited_content")
                self.assertNotIn(literal.decode(), message)
        self.set_content(b"# Guide\n\nOPENAI_API_KEY=your-api-key\n")
        self.assertEqual(len(load_bundle(self.root, self.bundle_id).documents), 1)

    def test_initial_artifacts_are_verified_without_repair(self):
        self.bundle_id = "initial"
        self.corpus = CORPUS
        self.inventory.pop("license_sha256")
        self.inventory["documents"][0].pop("raw_sha256")
        (self.root / self.corpus / "raw").mkdir()
        (self.root / self.corpus / LICENSE_PATH).write_bytes(self.license)
        (self.root / self.corpus / self.raw_relative).write_bytes(self.document)
        self.approve()
        outputs = build_outputs(self.root)
        sync_outputs(self.root, outputs, check=False)
        document, = load_bundle(self.root, "initial").documents
        self.assertEqual(document.normalized, outputs[CORPUS / "normalized/guide.md"])

        target = self.root / CORPUS / "chunks.jsonl"
        altered = target.read_bytes() + b" \n"
        target.write_bytes(altered)
        self.rejected("invalid_artifacts")
        self.assertEqual(target.read_bytes(), altered)


if __name__ == "__main__":
    unittest.main()
