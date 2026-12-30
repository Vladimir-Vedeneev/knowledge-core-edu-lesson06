"""Run the educational hybrid search from a Windows terminal."""

import argparse
import json
import sys
from pathlib import Path

from knowledge_core.indexes import IndexUnavailable
from knowledge_core.openai_provider import OpenAIProviderError
from knowledge_core.rag import DEFAULT_ANSWER_MODEL, DEFAULT_EMBEDDING_MODEL, InvalidQuestion, RagService, RagSettings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--answer-model", default=DEFAULT_ANSWER_MODEL)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("reindex", help="build and validate the current corpus generation")
    ask = subcommands.add_parser("ask", help="request a grounded answer and diagnostics")
    ask.add_argument("question")
    args = parser.parse_args()

    try:
        settings = RagSettings(embedding_model=args.embedding_model, answer_model=args.answer_model)
        service = RagService(Path(__file__).resolve().parents[1], settings=settings)
        result = service.reindex() if args.command == "reindex" else service.query(args.question)
        print(json.dumps({**result, "api_usage": service.provider.usage()}, indent=2))
        return int(result.get("status") == "error")
    except (IndexUnavailable, OpenAIProviderError) as error:
        print(f"Operation failed: {error.reason}", file=sys.stderr)
    except (InvalidQuestion, ValueError) as error:
        print(str(error), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
