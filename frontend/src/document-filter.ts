type SearchableDocument = { title: string; document_id: string; version: string };

export function filterDocuments<T extends SearchableDocument>(documents: readonly T[], query: string): T[] {
  const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  return documents.filter((document) => {
    const haystack = [document.title, document.document_id, document.version].join(" ").toLowerCase();
    return terms.every((term) => haystack.includes(term));
  });
}
