import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Documents, Settings } from "./admin";
import type { CorpusAction } from "./admin";
import { Chat, ErrorLine } from "./chat";
import type { Turn } from "./chat";
import { errorCode, jobIsActive, jsonBody, request } from "./api";
import type { Job, Models, QueryResult, Status } from "./api";
import "./styles.css";
import { Icon } from "./icons";

type View = "chat" | "map" | "documents" | "settings";

const KnowledgeMap = lazy(async () => ({ default: (await import("./knowledge-map")).KnowledgeMap }));

const navigation = [
  { key: "chat", label: "Чат", icon: "chat" },
  { key: "map", label: "Интеллект-центр", icon: "network" },
  { key: "documents", label: "Документы", icon: "documents" },
  { key: "settings", label: "Настройки", icon: "settings" },
] as const;

function currentView(): View {
  const value = new URLSearchParams(window.location.search).get("view");
  return navigation.some(({ key }) => key === value) ? value as View : "chat";
}

function App() {
  const [view, setView] = useState<View>(currentView);
  const [status, setStatus] = useState<Status | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);
  const [operationError, setOperationError] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);
  const [initialDocumentId, setInitialDocumentId] = useState<string>();
  const [mutating, setMutating] = useState(false);
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [pending, setPending] = useState(false);
  const [diagnosticId, setDiagnosticId] = useState<number>();
  const nextTurn = useRef(0);
  const queryBusy = useRef(false);
  const operationBusy = useRef(false);
  const activeJobId = jobIsActive(job) ? job?.id : undefined;
  const locked = mutating || Boolean(activeJobId) || status === null;

  const refresh = useCallback(async (signal?: AbortSignal, syncJob = true) => {
    try {
      const current = await request<Status>("/status", { signal });
      if (signal?.aborted) return;
      setStatus(current);
      setStatusError(null);
      if (syncJob) setJob(current.job);
    } catch (error) {
      if (!signal?.aborted) setStatusError(errorCode(error));
    }
  }, []);

  useEffect(() => {
    const control = new AbortController();
    void refresh(control.signal);
    return () => control.abort();
  }, [refresh]);

  useEffect(() => {
    if (!activeJobId) return;
    const control = new AbortController();
    const path = `/jobs/${encodeURIComponent(activeJobId)}`;
    let timer: number | undefined;

    async function poll() {
      try {
        const { job: current } = await request<{ job: Job }>(path, { signal: control.signal });
        if (control.signal.aborted) return;
        setPollError(null);
        if (!jobIsActive(current)) {
          await refresh(control.signal, false);
          if (control.signal.aborted) return;
          setJob(current);
          setRevision((value) => value + 1);
          return;
        }
        setJob(current);
      } catch (error) {
        if (control.signal.aborted) return;
        const code = errorCode(error);
        setPollError(code);
        if (code === "job_not_found") {
          await refresh(control.signal);
          if (!control.signal.aborted) setRevision((value) => value + 1);
          return;
        }
      }
      timer = window.setTimeout(() => void poll(), 750);
    }

    timer = window.setTimeout(() => void poll(), 300);
    return () => {
      control.abort();
      window.clearTimeout(timer);
    };
  }, [activeJobId, refresh]);

  function selectView(next: View, documentId?: string) {
    setOperationError(null);
    setInitialDocumentId(documentId);
    const location = new URL(window.location.href);
    if (next !== "chat") location.searchParams.set("view", next);
    else location.searchParams.delete("view");
    window.history.replaceState(null, "", location);
    setView(next);
  }

  async function ask(text: string) {
    const value = text.trim();
    if (!value || value.length > 2000 || queryBusy.current) return;
    queryBusy.current = true;
    const id = ++nextTurn.current;
    setPending(true);
    setQuestion("");
    setTurns((previous) => [{ id, question: value }, ...previous]);
    try {
      const result = await request<QueryResult>("/query", jsonBody("POST", { question: value }));
      setTurns((previous) => previous.map((turn) => turn.id === id ? { ...turn, result } : turn));
      setDiagnosticId(id);
    } catch (error) {
      setTurns((previous) => previous.map((turn) => turn.id === id ? { ...turn, question: errorCode(error) === "invalid_question" ? undefined : turn.question, error: errorCode(error) } : turn));
    } finally {
      queryBusy.current = false;
      setPending(false);
    }
  }

  async function run(path: string, method: "POST" | "PUT", payload: object) {
    if (locked || operationBusy.current) return;
    operationBusy.current = true;
    setMutating(true);
    setOperationError(null);
    setPollError(null);
    setJob(null);
    try {
      const response = await request<{ job: Job | null }>(path, jsonBody(method, payload));
      setJob(response.job);
      if (!jobIsActive(response.job)) {
        await refresh(undefined, false);
        setJob(response.job);
        setRevision((value) => value + 1);
      }
    } catch (error) {
      setOperationError(errorCode(error));
      await refresh();
    } finally {
      setMutating(false);
      operationBusy.current = false;
    }
  }

  const liveText = !turns.length ? "" : pending ? "Вопрос отправлен." :
    turns[0].result?.status === "answered" ? "Ответ получен." :
      turns[0].result?.status === "insufficient" ? "Недостаточно подтверждений для ответа." : "Ошибка запроса.";

  return <>
    <a className="skip-link" href="#main">К содержимому</a>
    <header className="app-header">
      <div className="header-inner">
        <div className="brand"><span className="brand-mark" aria-hidden="true"><Icon name="core" size={27} /></span>
          <span>Knowledge<span className="brand-core"> Core</span></span>
        </div>
        <nav aria-label="Разделы приложения">
          {navigation.map(({ key, label, icon }) => <button type="button" key={key} data-testid={`nav-${key}`}
            aria-current={view === key ? "page" : undefined} onClick={() => selectView(key)}><Icon name={icon} size={18} /><span>{label}</span></button>)}
        </nav>
        <span className="header-status" data-state={statusError ? "error" : status?.corpus.index_status ?? "pending"}>
          <span className="status-dot" aria-hidden="true" />
          {statusError ? "Сервер недоступен" : status?.corpus.index_status === "ready" ? "Индексы готовы" : status ? "Индексы ожидают" : "Подключение…"}
        </span>
      </div>
    </header>
    <div className="sr-only" role="status" aria-live="polite">{liveText}</div>
    {statusError && <div className="workspace status-alert">
      <ErrorLine code={statusError} />
      <button type="button" className="button secondary" onClick={() => void refresh()}>Обновить состояние</button>
    </div>}
    {view === "chat" && <Chat turns={turns} pending={pending} question={question} setQuestion={setQuestion} ask={(value) => void ask(value)}
      diagnosticId={diagnosticId} setDiagnosticId={setDiagnosticId} />}
    {view === "map" && <Suspense fallback={<main id="main" className="workspace" role="status">Загружаем карту знаний…</main>}>
      <KnowledgeMap result={turns.find((turn) => turn.id === diagnosticId)?.result ?? null}
        pending={pending} ask={(value) => void ask(value)} locked={locked} revision={revision}
        requestError={turns[0]?.error ?? null} onDocumentHistory={(documentId) => selectView("documents", documentId)} />
    </Suspense>}
    {view === "documents" && <Documents status={status} revision={revision} job={job} locked={locked} pollError={pollError} initialDocumentId={initialDocumentId}
      operationError={operationError} act={(action: CorpusAction) => void run("/corpus", "POST", action)}
      reindex={() => void run("/reindex", "POST", {})} />}
    {view === "settings" && <Settings status={status} locked={locked} job={job} pollError={pollError}
      operationError={operationError} save={(value: Models) => void run("/settings", "PUT", value)} />}
  </>;
}

const root = document.getElementById("root");
if (!root) throw new Error("Missing application root.");
createRoot(root).render(<App />);
