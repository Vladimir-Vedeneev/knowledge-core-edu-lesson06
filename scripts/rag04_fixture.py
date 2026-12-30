"""Serve an empty temporary corpus with two approved versions for browser checks."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn

from knowledge_core.corpus_sources import load_bundle
from knowledge_core.web import create_app
from scripts.prepare_corpus import file_bytes


PROJECT = Path(__file__).resolve().parents[1]
CORPUS = Path("data/educational")
ALTERNATE = "remote-config-v1-0-2"
CURRENT = "remote-config-v1-1-2"


def seed(root: Path) -> None:
    initial = load_bundle(PROJECT, "initial")
    documents = [doc for doc in initial.documents if doc.metadata["document_id"] == "remote-config"]
    if len(documents) != 1:
        raise RuntimeError("The approved Remote Config fixture is missing.")
    document = documents[0]
    original = json.loads(file_bytes(PROJECT, CORPUS / "sources.json"))
    entry = next(doc for doc in original["documents"] if doc["document_id"] == "remote-config")
    original["documents"] = [{**entry, "raw_sha256": document.metadata["raw_sha256"]}]
    original["license_sha256"] = sha256(initial.license_bytes).hexdigest()
    current = root / CORPUS / "imports" / CURRENT
    (current / "raw").mkdir(parents=True)
    (current / entry["raw_path"]).write_bytes(document.raw)
    (current / original["license_path"]).write_bytes(initial.license_bytes)
    current_bytes = (json.dumps(original, indent=2) + "\n").encode("utf-8")
    (current / "sources.json").write_bytes(current_bytes)

    alternate = CORPUS / "imports" / ALTERNATE
    inventory_file = alternate / "sources.json"
    inventory = json.loads(file_bytes(PROJECT, inventory_file))
    registry_file = CORPUS / "approved_bundles.json"
    registry = json.loads(file_bytes(PROJECT, registry_file))
    load_bundle(PROJECT, ALTERNATE)
    bundles = {ALTERNATE: registry["bundles"][ALTERNATE], CURRENT: {"inventory_sha256": sha256(current_bytes).hexdigest()}}
    (root / registry_file).write_text(json.dumps({"schema": 1, "bundles": bundles}), encoding="utf-8")
    paths = [inventory_file, alternate / inventory["license_path"]]
    paths.extend(alternate / document["raw_path"] for document in inventory["documents"])
    for relative in paths:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(file_bytes(PROJECT, relative))
    load_bundle(root, CURRENT)
    load_bundle(root, ALTERNATE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    with TemporaryDirectory(prefix="knowledge-core-web-fixture-") as directory:
        root = Path(directory)
        seed(root)
        app = create_app(project_root=root, frontend_path=PROJECT / "frontend/dist")
        uvicorn.run(app, host="127.0.0.1", port=args.port, proxy_headers=False, access_log=False)


if __name__ == "__main__":
    main()
