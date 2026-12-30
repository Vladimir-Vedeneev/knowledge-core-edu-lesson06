import { useId, useState } from "react";
import type { FormEvent } from "react";
import { faultText, sectionName, sourceHref } from "./api";
import { Icon } from "./icons";
import type { Channel, ContextChunk, QueryResult, Source, Verification } from "./api";

export type Turn = { id: number; question?: string; result?: QueryResult; error?: string };
type Panel = "vector" | "bm25" | "context" | "verification";

const stepLabels = { ok: "Выполнен", error: "Ошибка", not_run: "Не запускался" };
const decisionLabels = { keep: "Подтверждено", revise: "Уточнено", drop: "Исключено" };
const reviewReasons: Record<string, string> = {
  supported: "Источник подтверждает утверждение",
  irrelevant: "Не относится к вопросу",
  unsupported: "Нет подтверждения",
  value_mismatch: "Несовпадение значения",
  missing_condition: "Пропущено условие",
  source_conflict: "Разночтение источников",
  incomplete: "Утверждение неполное",
};
const insufficientReasons: Record<string, string> = {
  retrieval_floor: "Ни один фрагмент не прошёл порог для генерации ответа.",
  verification_insufficient: "После проверки в ответе осталось недостаточно подтверждённых сведений.",
  context_insufficient: "Модель не нашла достаточно сведений в выбранных фрагментах.",
};

function duration(milliseconds?: number) {
  if (milliseconds === undefined) return "—";
  if (milliseconds < 1000) return `${milliseconds.toLocaleString("ru-RU", { maximumFractionDigits: 1 })} мс`;
  return `${(milliseconds / 1000).toLocaleString("ru-RU", { maximumFractionDigits: 1 })} с`;
}

export function ErrorLine({ code }: { code: string }) {
  return <p className="message message-error" role="alert">
    {faultText(code)} {/^[a-z][a-z0-9_]{0,63}$/.test(code) && <code>{code}</code>}
  </p>;
}

function OriginLink({ source, title }: { source: Source; title?: string }) {
  const href = sourceHref(source.source_locator);
  return href ? <a data-testid="source-link" href={href} target="_blank" rel="noopener noreferrer">
    {title ?? "Открыть строки в GitHub"} <span aria-hidden="true">↗</span>
  </a> : <code>{source.source_locator}</code>;
}

function Sources({ sources }: { sources: Source[] }) {
  return <section className="answer-sources" data-testid="sources" aria-label="Источники ответа">
    <h3>Источники <span className="count">{sources.length}</span></h3>
    {sources.length === 0 ? <p className="muted">Цитируемых фрагментов нет.</p> : <ol className="source-list">
      {sources.map((source) => <li key={source.chunk_id} className="source-row"
        data-chunk-id={source.chunk_id} data-version={source.version}>
        <div>
          <OriginLink source={source} title={sectionName(source) || source.document_id} />
          <p className="muted">{source.document_id} · версия <code>{source.version}</code></p>
          <code className="chunk-id">{source.chunk_id}</code>
        </div>
      </li>)}
    </ol>}
  </section>;
}

function SearchPanel({ name, channel, question }: { name: "vector" | "bm25"; channel: Channel; question: string }) {
  return <div data-testid={`${name}-results`}>
    <div className="panel-head">
      <h3>{name === "vector" ? "Векторный поиск" : "Лексический поиск BM25"}</h3>
      <span data-testid={`${name}-status`} data-status={channel.state} className="step-state">{stepLabels[channel.state]}</span>
    </div>
    <p className="mono-info">{channel.hits.length} фрагм. · {duration(channel.elapsed_ms)}</p>
    {channel.state !== "not_run" && <div className="search-query">
      <span className="detail-label">Поисковый запрос</span>
      <p>{channel.query ?? question}</p>
    </div>}
    {channel.translation_error && <p className="message message-warning">
      Английские термины недоступны. BM25 получил исходный запрос. <code>{channel.translation_error}</code>
    </p>}
    {channel.error && <ErrorLine code={channel.error} />}
    {channel.state === "ok" && !channel.hits.length && <p className="muted">Совпадений нет.</p>}
    <ol className="rank-list">
      {channel.hits.map((hit) => <li key={hit.chunk_id} data-testid="diagnostic-row" data-chunk-id={hit.chunk_id}
        data-version={hit.version} data-rank={hit.rank} data-score={hit.score}>
        <span className="rank" aria-label={`Ранг ${hit.rank}`}>{hit.rank}</span>
        <div className="rank-entry">
          <strong>{sectionName(hit) || hit.document_id}</strong>
          <p className="muted">{hit.document_id} · <code>{hit.version}</code></p>
          <code className="chunk-id">{hit.chunk_id}</code>
        </div>
        <code className="score" title={name === "vector" ? "Косинусное сходство" : "Балл BM25"}>{hit.score.toFixed(4)}</code>
      </li>)}
    </ol>
  </div>;
}

function FinalContext({ chunks, generationMs, reason }: { chunks: ContextChunk[]; generationMs?: number; reason?: string }) {
  return <div data-testid="final-context">
    <div className="panel-head"><h3>Итоговый контекст</h3><span className="count">{chunks.length}</span></div>
    <p className="mono-info">RRF · {chunks.reduce((sum, chunk) => sum + chunk.token_estimate, 0)} токенов (оценка)</p>
    {generationMs === undefined && chunks.length > 0 && <p className="muted">
      Поиск сформировал эти фрагменты. Вызов модели ответа не выполнялся.
    </p>}
    {generationMs !== undefined && <p className="muted">Генерация · {duration(generationMs)}</p>}
    {!chunks.length && <p className="muted">Контекст для генерации отсутствует.</p>}
    {reason && Object.hasOwn(insufficientReasons, reason) && <p className="message message-warning">{insufficientReasons[reason]}</p>}
    <ol className="context-list">
      {chunks.map((chunk) => <li key={chunk.chunk_id} data-testid="diagnostic-row" data-chunk-id={chunk.chunk_id}
        data-version={chunk.version} data-rank={chunk.rank} data-score={chunk.score}>
        <details open={chunk.rank === 1 || undefined}>
          <summary><span className="rank">{chunk.rank}</span> <strong>{sectionName(chunk) || chunk.document_id}</strong></summary>
          <div className="context-content">
            <p className="muted">{chunk.document_id} · версия <code>{chunk.version}</code></p>
            <p className="mono-info">RRF {chunk.score.toFixed(6)} · Vector {chunk.channel_ranks.vector ?? "—"} · BM25 {chunk.channel_ranks.bm25 ?? "—"}</p>
            <code className="chunk-id">{chunk.chunk_id}</code>
            <p className="small-link"><OriginLink source={chunk} /></p>
            <pre data-testid="diagnostic-text" className="exact-text">{chunk.text}</pre>
          </div>
        </details>
      </li>)}
    </ol>
  </div>;
}

function VerificationPanel({ check }: { check: Verification }) {
  const decisions = check.decisions ?? [];
  return <div data-testid="verification-results">
    <div className="panel-head">
      <h3>Проверка утверждений</h3>
      <span data-testid="verification-status" data-status={check.state} className="step-state">
        {check.state === "not_run" ? "Не запускалась" : check.state === "ok" ? "Выполнена" : "Ошибка"}
      </span>
    </div>
    {check.model && <p className="mono-info">{check.model} · {duration(check.elapsed_ms)}</p>}
    {check.error && <ErrorLine code={check.error} />}
    {check.verdict && <p className="review-verdict">
      {check.verdict === "answered" ? "Подтверждений достаточно для ответа" : "Подтверждений недостаточно"}
    </p>}
    {check.draft_claims !== undefined && <dl className="review-counts">
      <div><dt>Черновик</dt><dd>{check.draft_claims}</dd></div>
      <div><dt>Итог</dt><dd>{check.final_claims ?? "—"}</dd></div>
      {check.state === "ok" && Object.entries(decisionLabels).map(([action, label]) => <div key={action}>
        <dt>{label}</dt><dd>{decisions.filter((decision) => decision.action === action).length}</dd>
      </div>)}
    </dl>}
    {decisions.length > 0 && <ol className="rank-list verification-list">
      {decisions.map((decision) => <li key={decision.claim_id} data-testid="verification-row" data-action={decision.action}>
        <span className="rank">{decision.claim_id}</span>
        <div><strong>{decisionLabels[decision.action]}</strong><p className="muted">
          {Object.hasOwn(reviewReasons, decision.reason) ? reviewReasons[decision.reason] : decision.reason}
        </p></div>
      </li>)}
    </ol>}
  </div>;
}

export function Diagnostics({ result }: { result?: QueryResult }) {
  const [panel, setPanel] = useState<Panel>("vector");
  const baseId = useId();
  const entries: { key: Panel; label: string; count?: number }[] = [
    { key: "vector", label: "Vector", count: result?.diagnostics.vector.hits.length },
    { key: "bm25", label: "BM25", count: result?.diagnostics.bm25.hits.length },
    { key: "context", label: "Контекст", count: result?.diagnostics.final_context.length },
    { key: "verification", label: "Проверка", count: result?.diagnostics.verification.final_claims },
  ];

  return <aside className="diagnostics" data-testid="diagnostics" aria-label="Диагностика поиска">
    <div className="diagnostics-title">
      <span aria-hidden="true" className="signal-mark"><i /><i /><i /></span>
      <div><h2>Диагностика</h2><p>Поиск и проверка ответа</p></div>
    </div>
    {result ? <>
      <div className="diagnostics-overview">
        <span className="detail-label">Исходный запрос</span>
        <p data-testid="diagnostics-question">{result.question}</p>
        <dl className="request-meta">
          <div><dt>Запрос</dt><dd><code>{result.request_id}</code></dd></div>
          <div><dt>Время</dt><dd>{duration(result.diagnostics.elapsed_ms)}</dd></div>
          <div><dt>Снимок</dt><dd>{result.diagnostics.snapshot?.snapshot_id ?? "—"}</dd></div>
          <div><dt>Ответ</dt><dd>{result.diagnostics.answer_model}</dd></div>
          <div><dt>Embeddings</dt><dd>{result.diagnostics.embedding_model}</dd></div>
        </dl>
      </div>
      <div className="panel-tabs" role="group" aria-label="Раздел диагностики">
        {entries.map(({ key, label, count }) => <button key={key} type="button" data-testid={`tab-${key}`}
          aria-pressed={panel === key} aria-controls={`${baseId}-${key}`} onClick={() => setPanel(key)}>
          {label}{count !== undefined && <span className="tab-count">{count}</span>}
        </button>)}
      </div>
      <div className="diagnostics-body">
        <div id={`${baseId}-vector`} hidden={panel !== "vector"}>
          <SearchPanel name="vector" channel={result.diagnostics.vector} question={result.question} />
        </div>
        <div id={`${baseId}-bm25`} hidden={panel !== "bm25"}>
          <SearchPanel name="bm25" channel={result.diagnostics.bm25} question={result.question} />
        </div>
        <div id={`${baseId}-context`} hidden={panel !== "context"}>
          <FinalContext chunks={result.diagnostics.final_context} generationMs={result.diagnostics.generation_ms} reason={result.diagnostics.reason} />
        </div>
        <div id={`${baseId}-verification`} hidden={panel !== "verification"}>
          <VerificationPanel check={result.diagnostics.verification} />
        </div>
      </div>
    </> : <div className="diagnostics-empty"><p>После запроса откроется весь путь к ответу.</p><ol className="diagnostic-flow"><li><Icon name="search" /><span><strong>Vector + BM25</strong><small>Смысловой и лексический поиск</small></span></li><li><Icon name="layers" /><span><strong>Контекст RRF</strong><small>Объединение и ранжирование</small></span></li><li><Icon name="check" /><span><strong>Проверка</strong><small>Утверждения и источники</small></span></li></ol></div>}
  </aside>;
}

export function Chat({ turns, pending, question, setQuestion, ask, diagnosticId, setDiagnosticId }: {
  turns: Turn[];
  pending: boolean;
  question: string;
  setQuestion: (value: string) => void;
  ask: (value: string) => void;
  diagnosticId: number | undefined;
  setDiagnosticId: (id: number) => void;
}) {
  const activeResult = turns.find((turn) => turn.id === diagnosticId)?.result;
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    ask(question);
  }

  return <div className="workspace chat-layout">
    <main className="chat-main" id="main">
      <div className="page-heading">
        <h1>Поддержка Hermes Agent</h1>
        <p>Ответы по официальной документации. Каждый существенный факт — с проверяемым источником.</p>
      </div>
      <form className="composer" onSubmit={submit} aria-busy={pending}>
        <label htmlFor="question-input">Вопрос о Hermes Agent</label>
        <textarea id="question-input" data-testid="question-input" value={question}
          placeholder="Например, как запустить Hermes Agent после установки?" maxLength={2000}
          onChange={(event) => setQuestion(event.target.value)} rows={3} required />
        <div className="composer-actions">
          <span className="mono-info">{question.length} / 2000</span>
          <button type="submit" className="button primary" data-testid="ask-button" disabled={!question.trim() || pending}>
            {pending ? "Идёт поиск…" : "Отправить"} <Icon name="send" size={17} />
          </button>
        </div>
      </form>
      {turns.length === 0 && <section className="starter-questions" aria-label="Примеры вопросов"><h2>С чего начать</h2><div>{["Как возобновить последнюю сессию?", "Как переключить модель в текущем чате?", "Что происходит при ошибке HTTP 429?"].map((example) => <button key={example} type="button" onClick={() => setQuestion(example)}><Icon name="chat" size={18} /><span>{example}</span><Icon name="arrow" size={16} /></button>)}</div></section>}
      <section className="conversation" aria-label="История вопросов">
        {turns.map((turn) => <article className="turn" data-testid="chat-result" key={turn.id}>
          <div className="question-heading"><h2>{turn.result?.question ?? turn.question ?? (turn.error === "invalid_question" ? "Недопустимый запрос" : turn.error ? "Запрос" : "Вопрос отправлен")}</h2></div>
          {!turn.result && !turn.error && <p className="loading-line" role="status" data-testid="query-loading">
            <span className="spinner" aria-hidden="true" /> Ищем источники и проверяем ответ…
          </p>}
          {turn.error && <><p className="result-status" data-testid="query-status" data-status="error">Ошибка запроса</p>
            <ErrorLine code={turn.error} />
            {turn.error === "invalid_question" ? <button type="button" className="button secondary" onClick={() => { setQuestion(""); document.getElementById("question-input")?.focus(); }}>Ввести другой вопрос</button> : turn.question && <button type="button" disabled={pending} className="button secondary" onClick={() => ask(turn.question!)}>Повторить запрос</button>}
          </>}
          {turn.result && <div className="answer-content">
            <div className="answer-heading">
              <p className="result-status" data-testid="query-status" data-status={turn.result.status}>
                {turn.result.status === "answered" ? "Ответ" : turn.result.status === "insufficient" ? "Недостаточно подтверждений" : "Ошибка запроса"}
              </p>
              <button type="button" className="text-button" aria-pressed={diagnosticId === turn.id}
                onClick={() => setDiagnosticId(turn.id)}>Диагностика{diagnosticId === turn.id ? " · открыта" : ""}</button>
            </div>
            {turn.result.status === "error" && <ErrorLine code={turn.result.error ?? "query_error"} />}
            {turn.result.answer && <div className="answer-text" data-testid="answer-text">{turn.result.answer}</div>}
            <Sources sources={turn.result.sources} />
          </div>}
          {turn.result && <div className="turn-actions">
            <button type="button" disabled={pending} className="text-button" onClick={() => ask(turn.result!.question)}>Повторить запрос</button>
          </div>}
        </article>)}
      </section>
    </main>
    <Diagnostics result={activeResult} />
  </div>;
}
