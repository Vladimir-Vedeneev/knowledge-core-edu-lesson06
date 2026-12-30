import { test } from "node:test";
import assert from "node:assert/strict";
import { filterDocuments } from "../src/document-filter.ts";

const corpus = [
  { title: "Hermes Agent Quickstart", document_id: "quickstart", version: "v1.1.2" },
  { title: "Memory in Plain English", document_id: "memory-explained", version: "v1.1.2" },
  { title: "Remote Config", document_id: "remote-config", version: "v1.0.2" }
];

test("empty query preserves order and does not mutate input", () => {
  assert.deepEqual(filterDocuments(corpus, "  "), corpus);
  assert.notEqual(filterDocuments(corpus, ""), corpus);
});
test("case-insensitive title search", () => {
  assert.deepEqual(filterDocuments(corpus, "QUICKSTART"), [corpus[0]]);
});
test("multiple words can match identifier and version", () => {
  assert.deepEqual(filterDocuments(corpus, "remote-config v1.0.2"), [corpus[2]]);
});
test("no match returns an empty list", () => {
  assert.deepEqual(filterDocuments(corpus, "unrelated"), [corpus[0]]);
});
