# Knowledge Core — educational RAG

Educational technical support assistant for Hermes Agent v1.1.2 with hybrid vector/BM25 retrieval and source citations. The public release uses React, FastAPI and OpenAI. Hermes documentation is MIT-licensed. See `data/educational/raw/LICENSE` and `data/educational/sources.json`.

## Public release

See [Public deployment](PUBLIC_DEPLOYMENT.md) for the supported endpoints, dependency scope, request limits and Security Gate. The public release uses an immutable corpus and OpenAI vectors without the previous local ChromaDB runtime.

No private corporate data, live storage, keys, logs, private project documents or snapshots are included. This checkout contains the approved educational corpus, not a prebuilt live index.

## Historical local baseline

The earlier local RAG with writable SQLite and ChromaDB is preserved at `lesson06-baseline`. Use `git worktree add --detach ../knowledge-core-edu-rollback lesson06-baseline` to inspect that checkout independently. Its former ChromaDB and orjson versions have unresolved advisories, so use it only as an archival local checkpoint. The original local project lives separately.
