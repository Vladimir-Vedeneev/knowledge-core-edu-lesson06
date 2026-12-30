# Knowledge Core — educational RAG

Local technical support assistant for Hermes Agent v1.1.2, with hybrid vector/BM25 retrieval and source citations. React/TypeScript, FastAPI/Python, SQLite, ChromaDB and OpenAI. Hermes documentation is MIT-licensed; see data/educational/raw/LICENSE and sources.json.

## Local mode (Windows)

Install Python 3.13, uv and Node.js. Set OPENAI_API_KEY in the local environment (never commit it). Run `./run-local.ps1 -Setup` to build and serve on loopback. This local single-user server must not be exposed unchanged on the public internet.

No private corporate data, live storage, keys, logs, private project documents or snapshots are included. This checkout contains the approved educational corpus, not a prebuilt live index.

## Lesson 06

Isolated teaching copy. Baseline tag: lesson06-baseline. For non-destructive rollback, use `git worktree add --detach ../knowledge-core-edu-rollback lesson06-baseline` to create an independent baseline checkout.

Public AI runtime and deployment are pending separate approval and validation.
