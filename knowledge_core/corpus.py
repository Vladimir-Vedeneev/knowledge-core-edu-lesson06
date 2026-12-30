"""Manage the local educational corpus and its SQLite snapshot history."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from knowledge_core.corpus_sources import CorpusSourceError, load_bundle
from knowledge_core.corpus_store import CorpusStore, CorpusStoreError


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    import_command = commands.add_parser("import", help="import a bundle from the local approval registry")
    import_command.add_argument("bundle_id")
    replace = commands.add_parser("replace", help="activate an approved version for an existing document")
    replace.add_argument("document_id")
    replace.add_argument("bundle_id")
    deactivate = commands.add_parser("deactivate", help="exclude a document from the active snapshot and retain its history")
    deactivate.add_argument("document_id")
    history = commands.add_parser("history", help="show stored versions and snapshot membership")
    history.add_argument("document_id")
    commands.add_parser("status", help="show the active snapshot and indexing readiness")
    commands.add_parser("documents", help="list active document metadata")
    commands.add_parser("events", help="show the local operation journal")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, project_root: Path = PROJECT_ROOT) -> int:
    args = parse_arguments(argv)
    try:
        store = CorpusStore(project_root)
        if args.command in {"import", "replace"}:
            try:
                bundle = load_bundle(project_root, args.bundle_id)
            except CorpusSourceError as error:
                store.record_rejection(args.command, error.reason)
                raise
            result = store.apply_bundle(bundle, replace_document_id=getattr(args, "document_id", None))
        elif args.command == "deactivate":
            result = store.deactivate(args.document_id)
        elif args.command == "history":
            result = store.history(args.document_id)
        else:
            result = {"status": store.status, "documents": store.documents, "events": store.events}[args.command]()
    except (CorpusSourceError, CorpusStoreError) as error:
        print(f"Corpus operation rejected: {error}", file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error):
        print("Corpus operation failed: local SQLite storage is unavailable.", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
