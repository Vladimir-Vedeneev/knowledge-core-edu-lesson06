import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { createRoot } from "react-dom/client";
import { filterDocuments } from "./document-filter";
import { Icon } from "./icons";
import "./public-demo.css";

type Document = { document_id: string; title: string; version: string; source_uri: string };
type Source = { title: string; url: string };
type Answer = { status: "answered" | "insufficient"; answer: string; sources: Source[] };
type Turn =
  | { state: "loading"; question: string }
  | { state: "complete"; question: string; response: Answer }
  | { state: "unavailable"; question: string };

const MAX_QUESTION_BYTES = 800;
const SOURCE_PATH = /^\/NousResearch\/hermes-agent\/blob\/[a-f0-9]{40}\/(?:[a-zA-Z0-9_-]+\/)*[a-zA-Z0-9_-]+\.mdx?$/;

function sourceLink(candidate: string): string | undefined {
  try {
    const url = new URL(candidate);
    if (url.origin === "https://github.com" && !url.username && !url.password
      && !url.search && SOURCE_PATH.test(url.pathname)) {
      return url.href;
    }
  } catch {
    // Invalid source metadata has no navigable link.
  }
  return undefined;
}

function SourceTitle({ title, url }: { title: string; url: string }) {
  const link = sourceLink(url);
  return link ? <a href={link} rel="noreferrer">{title}</a> : <span>{title}</span>;
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(path, { ...options, redirect: "error", credentials: "same-origin" });
  if (!response.ok) throw new Error("Demo unavailable");
  return response.json() as Promise<T>;
}

function QuestionForm({ turn, onTurn }: { turn: Turn | null; onTurn: (turn: Turn) => void }) {
  const [input, setInput] = useState("");
  const question = input.trim();
  const bytes = new TextEncoder().encode(question).length;
  const tooLong = bytes > MAX_QUESTION_BYTES;
  const busy = turn?.state === "loading";

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!question || tooLong || busy) return;
    onTurn({ state: "loading", question });
    try {
      const response = await request<Answer>("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      onTurn({ state: "complete", question, response });
    } catch {
      onTurn({ state: "unavailable", question });
    }
  }

  return <form className="demo-panel demo-composer" onSubmit={submit}>
    <label htmlFor="question">Вопрос</label>
    <textarea id="question" rows={3} value={input} onChange={(event) => setInput(event.target.value)}
      placeholder="Как установить Hermes Agent?" aria-describedby="question-size"
      aria-invalid={tooLong || undefined} required />
    <div className="demo-form-footer">
      <p id="question-size" className={tooLong ? "demo-error" : "demo-muted"}>
        {bytes} / {MAX_QUESTION_BYTES} байт
      </p>
      <button type="submit" disabled={!question || tooLong || busy}><Icon name="send" size={18} />Спросить</button>
    </div>
  </form>;
}

function AnswerPanel({ turn }: { turn: Turn }) {
  return <article className="demo-panel demo-answer">
    <h2 className="demo-answer-question">{turn.question}</h2>
    <div role="status">
      {turn.state === "loading" && <p className="demo-muted">Ищем в документации…</p>}
      {turn.state === "unavailable" && <p className="demo-error">Ответ временно недоступен. Попробуйте позже.</p>}
      {turn.state === "complete" && <>
        <h3>{turn.response.status === "answered" ? "Ответ" : "В базе недостаточно сведений"}</h3>
        <p className="demo-answer-text">{turn.response.answer}</p>
      </>}
    </div>
    {turn.state === "complete" && turn.response.sources.length > 0 && <section className="demo-sources" aria-label="Источники">
      <h3>Источники</h3>
      <ul>
        {turn.response.sources.map((source, index) => <li key={`${source.url}:${index}`}>
          <SourceTitle title={source.title} url={source.url} />
        </li>)}
      </ul>
    </section>}
  </article>;
}

function Documents() {
  const [documents, setDocuments] = useState<Document[] | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [query, setQuery] = useState("");
  const visibleDocuments = filterDocuments(documents ?? [], query);
  useEffect(() => {
    const controller = new AbortController();
    request<{ documents: Document[] }>("/api/documents", { signal: controller.signal }).then(
      ({ documents }) => setDocuments(documents),
      () => {
        if (!controller.signal.aborted) setUnavailable(true);
      },
    );
    return () => controller.abort();
  }, []);

  return <>
    <div className="demo-heading">
      <h1>Документы</h1>
      <p className="demo-muted">Публичные материалы Hermes Agent в учебной базе.</p>
    </div>
    <section className="demo-panel" aria-label="Документы учебной базы">
      {unavailable ? <p className="demo-error" role="status">Список документов временно недоступен.</p>
        : documents === null ? <p className="demo-muted" role="status">Загружаем документы…</p>
          : documents.length === 0 ? <p className="demo-muted">В учебной базе нет документов.</p>
            : <>
              <div className="demo-document-filter">
                <label htmlFor="document-filter">Фильтр документов</label>
                <input id="document-filter" type="search" placeholder="Название, идентификатор или версия"
                  value={query} onChange={(event) => setQuery(event.target.value)} aria-describedby="document-filter-count" />
                <p id="document-filter-count" className="demo-muted" role="status">
                  Найдено: {visibleDocuments.length} из {documents.length}
                </p>
              </div>
              {visibleDocuments.length === 0 ? <p className="demo-muted">По фильтру ничего не найдено.</p>
                : <ul className="demo-document-list">
                  {visibleDocuments.map((document) => <li key={document.document_id} data-document-id={document.document_id}>
                    <SourceTitle title={document.title} url={document.source_uri} />
                    <p className="demo-muted">{document.document_id} · {document.version}</p>
                  </li>)}
                </ul>}
            </>}
    </section>
  </>;
}

function App() {
  const isDocuments = () => window.location.hash === "#documents";
  const [documents, setDocuments] = useState(isDocuments);
  const [turn, setTurn] = useState<Turn | null>(null);
  useEffect(() => {
    const onHashChange = () => setDocuments(isDocuments());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  return <>
    <header className="demo-header">
      <div className="demo-shell demo-bar">
        <a className="demo-brand" href="#chat"><Icon name="core" size={25} /><span>Knowledge <strong>Core</strong></span></a>
        <nav aria-label="Разделы">
          <a href="#chat" aria-current={!documents ? "page" : undefined}><Icon name="chat" size={18} />Чат</a>
          <a href="#documents" aria-current={documents ? "page" : undefined}>
            <Icon name="documents" size={18} />Документы
          </a>
        </nav>
      </div>
    </header>
    <main className="demo-shell" id="main">
      {documents ? <Documents /> : <>
        <div className="demo-heading">
          <h1>Чат по Hermes Agent</h1>
          <p className="demo-muted">Задайте вопрос о Hermes Agent. Ответ опирается на публичную документацию.</p>
        </div>
        <QuestionForm turn={turn} onTurn={setTurn} />
        {turn && <AnswerPanel turn={turn} />}
      </>}
    </main>
  </>;
}

createRoot(document.getElementById("root")!).render(<App />);
