import { filterDocuments } from "./document-filter";
import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { errorCode, jobIsActive, request, sectionName, sourceHref } from "./api";
import type { Chunk, DocumentMetadata, DocumentVersion, Job, Models, Status } from "./api";
import { ErrorLine } from "./chat";

export type CorpusAction = { action: "import" | "replace" | "deactivate"; bundle_id?: string; document_id?: string };

const jobLabels: Record<string, string> = {
  import: "Импорт документов",
  replace: "Замена документа",
  deactivate: "Отключение документа",
  reindex: "Переиндексация",
  settings: "Обновление модели embeddings",
  embedding_model: "Обновление модели embeddings",
  corpus: "Обновление документов",
};
const phaseLabels: Record<string, string> = {
  queued: "В очереди",
  preparing: "Подготовка",
  staging: "Подготовка снимка документов",
  validating_bundle: "Проверка пакета документов",
  updating_corpus: "Подготовка новой версии корпуса",
  indexing: "Построение поисковых индексов",
  reindexing: "Построение поисковых индексов",
  publishing: "Активация поколения",
  completed: "Завершено",
  done: "Завершено",
  failed: "Сбой операции",
};

export function JobNotice({ job, pollError }: { job: Job | null; pollError: string | null }) {
  return <>
    {job && <div className={`job-notice job-${job.state}`} role="status" data-testid="index-job" data-status={job.state} data-job-id={job.id}>
      <strong>{Object.hasOwn(jobLabels, job.kind) ? jobLabels[job.kind] : "Обновление базы"}</strong>
      <div>
        {jobIsActive(job) && <span className="spinner" aria-hidden="true" />}
        {job.state === "failed" ? "Сбой операции" : job.state === "succeeded" ? "Завершено" :
          Object.hasOwn(phaseLabels, job.phase) ? phaseLabels[job.phase] : `Выполняется · ${job.phase}`}
      </div>
      {job.error && <ErrorLine code={job.error} />}
    </div>}
    {pollError && <ErrorLine code={pollError} />}
  </>;
}

function DocumentLink({ uri }: { uri: string }) {
  const href = sourceHref(uri);
  return href ? <a href={href} target="_blank" rel="noopener noreferrer">Открыть источник на GitHub <span aria-hidden="true">↗</span></a> : <code>{uri}</code>;
}

function DocumentDetail({ document, revision, active }: { document: DocumentMetadata; revision: number; active: boolean }) {
  const [versions, setVersions] = useState<DocumentVersion[] | null>(null);
  const [chunks, setChunks] = useState<Chunk[] | null>(null);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [chunkError, setChunkError] = useState<string | null>(null);

  useEffect(() => {
    const control = new AbortController();
    const path = `/documents/${encodeURIComponent(document.document_id)}`;
    const options = { signal: control.signal };
    setVersions(null);
    setChunks(null);
    setHistoryError(null);
    setChunkError(null);
    void request<{ versions: DocumentVersion[] }>(`${path}/history`, options).then((response) => {
      if (!control.signal.aborted) setVersions(response.versions);
    }).catch((error: unknown) => {
      if (!control.signal.aborted) setHistoryError(errorCode(error));
    });
    if (active) {
      void request<{ chunks: Chunk[] }>(`${path}/chunks`, options).then((response) => {
        if (!control.signal.aborted) setChunks(response.chunks);
      }).catch((error: unknown) => {
        if (!control.signal.aborted) setChunkError(errorCode(error));
      });
    }
    return () => control.abort();
  }, [document.document_id, revision, active]);

  return <div className="document-detail">
    <h2>{document.title}</h2>
    <p className="mono-info">{document.document_id} · {active ? `версия ${document.version}` : "отключён"}</p>
    <dl className="document-meta">
      <div><dt>Получен</dt><dd>{document.retrieved_at}</dd></div>
      <div><dt>Лицензия</dt><dd>{document.license}</dd></div>
      <div><dt>Источник</dt><dd><DocumentLink uri={document.source_uri} /></dd></div>
    </dl>
    <section className="document-section" data-testid="document-history" aria-label="История версий">
      <h3>История версий {versions && <span className="count">{versions.length}</span>}</h3>
      {historyError ? <ErrorLine code={historyError} /> : versions === null ? <p className="muted" role="status">Загружаем историю…</p> :
        versions.length === 0 ? <p className="muted">Версий нет.</p> : <ul className="history-list">
          {versions.map((version) => <li key={version.storage_version_id} data-active={version.active} data-version={version.version}>
            <strong>{version.version}</strong>
            <span className="mono-info">{version.active ? "Активная" : "Архивная"} · {version.chunk_count} фрагм.</span>
            <code className="chunk-id">{version.commit}</code>
            <p className="muted">Снимки {version.snapshot_ids.join(", ") || "—"}</p>
            <DocumentLink uri={version.source_uri} />
          </li>)}
        </ul>}
    </section>
    <section className="document-section" data-testid="document-chunks" aria-label="Активные фрагменты">
      <h3>Активные фрагменты {chunks && <span className="count">{chunks.length}</span>}</h3>
      {!active ? <p className="muted">Документ исключён из активного снимка.</p> : chunkError ? <ErrorLine code={chunkError} /> :
        chunks === null ? <p className="muted" role="status">Загружаем фрагменты…</p> : chunks.length === 0 ?
          <p className="muted">В активном снимке нет фрагментов документа.</p> : <ol className="context-list">
            {chunks.map((chunk) => <li key={chunk.chunk_id}>
              <details>
                <summary><span className="rank">{chunk.ordinal}</span> <strong>{sectionName(chunk) || chunk.document_id}</strong></summary>
                <div className="context-content">
                  <p className="mono-info">Версия {chunk.version} · {chunk.token_estimate} токенов (оценка)</p>
                  <code className="chunk-id">{chunk.chunk_id}</code>
                  <p className="small-link"><DocumentLink uri={chunk.source_locator} /></p>
                  <pre className="exact-text">{chunk.text}</pre>
                </div>
              </details>
            </li>)}
          </ol>}
    </section>
  </div>;
}

export function Documents({ status, revision, job, locked, pollError, operationError, act, reindex, initialDocumentId }: {
  status: Status | null;
  revision: number;
  job: Job | null;
  locked: boolean;
  pollError: string | null;
  operationError: string | null;
  act: (action: CorpusAction) => void;
  reindex: () => void;
  initialDocumentId?: string;
}) {
  const [documents, setDocuments] = useState<DocumentMetadata[] | null>(null);
  const [documentFilter, setDocumentFilter] = useState("");
  const visibleDocuments = filterDocuments(documents ?? [], documentFilter);
  const [bundles, setBundles] = useState<string[] | null>(null);
  const [documentError, setDocumentError] = useState<string | null>(null);
  const [bundleError, setBundleError] = useState<string | null>(null);
  const [selected, setSelected] = useState<DocumentMetadata | null>(null);
  const [bundle, setBundle] = useState("");
  const [confirmation, setConfirmation] = useState(false);
  const activeDocument = documents?.find((document) => document.document_id === (selected?.document_id ?? initialDocumentId));
  const detailDocument = activeDocument ?? selected;
  const validBundle = bundles?.includes(bundle) ?? false;

  useEffect(() => {
    const control = new AbortController();
    const options = { signal: control.signal };
    setDocumentError(null);
    setBundleError(null);
    void request<{ documents: DocumentMetadata[] }>("/documents", options).then((response) => {
      if (!control.signal.aborted) setDocuments(response.documents);
    }).catch((error: unknown) => {
      if (!control.signal.aborted) setDocumentError(errorCode(error));
    });
    void request<{ bundles: string[] }>("/bundles", options).then((response) => {
      if (!control.signal.aborted) setBundles(response.bundles);
    }).catch((error: unknown) => {
      if (!control.signal.aborted) setBundleError(errorCode(error));
    });
    return () => control.abort();
  }, [revision]);

  return <main className="workspace admin-layout" id="main" data-testid="documents-view">
    <div className="page-heading"><h1>Документы</h1><p>Источники Hermes Agent, версии и фрагменты активного индекса.</p></div>
    <section className="corpus-metrics" aria-label="Активный снимок">
      <div><span>Документы</span><strong>{status?.corpus.document_count ?? "—"}</strong></div>
      <div><span>Фрагменты</span><strong>{status?.corpus.chunk_count ?? "—"}</strong></div>
      <div><span>Снимок</span><strong>{status?.corpus.snapshot_id ?? "—"}</strong></div>
      <div><span>Индексы</span><strong>{status?.corpus.index_status === "ready" ? "Готовы" : status ? "Ожидают" : "—"}</strong></div>
    </section>
    <section className="maintenance" aria-label="Управление базой">
      <div className="panel-head"><h2>Управление базой</h2>
        <button type="button" className="button secondary" data-testid="reindex-button" disabled={locked} onClick={reindex}>Переиндексировать</button>
      </div>
      <label htmlFor="bundle-id">Разрешённый локальный пакет</label>
      <div className="bundle-controls">
        <select id="bundle-id" data-testid="bundle-selector" value={bundle} disabled={!bundles?.length || locked}
          onChange={(event) => setBundle(event.target.value)}>
          <option value="">{bundles === null ? "Загрузка пакетов…" : bundles.length ? "Выберите пакет" : "Пакеты отсутствуют"}</option>
          {bundles?.map((entry) => <option key={entry} value={entry}>{entry}</option>)}
        </select>
        <button type="button" className="button primary" data-testid="import-bundle" disabled={!validBundle || locked}
          onClick={() => act({ action: "import", bundle_id: bundle })}>Импортировать</button>
        <button type="button" className="button secondary" data-testid="replace-document" disabled={!activeDocument || !validBundle || locked}
          onClick={() => activeDocument && act({ action: "replace", bundle_id: bundle, document_id: activeDocument.document_id })}>Заменить выбранный</button>
      </div>
      {activeDocument && <div className="deactivate-controls">
        <p className="muted">Выбран документ <strong>{activeDocument.title}</strong></p>
        {confirmation ? <div className="confirm" role="group" aria-label="Подтверждение отключения">
          <p>Исключить документ из поиска и обновить индексы?</p>
          <button type="button" className="button danger" data-testid="confirm-deactivate" disabled={locked} onClick={() => {
            setConfirmation(false);
            act({ action: "deactivate", document_id: activeDocument.document_id });
          }}>Подтвердить отключение</button>
          <button type="button" className="button secondary" onClick={() => setConfirmation(false)}>Отмена</button>
        </div> : <button type="button" className="text-button danger-text" data-testid="deactivate-document"
          disabled={locked} onClick={() => setConfirmation(true)}>Отключить документ</button>}
      </div>}
      {bundleError && <ErrorLine code={bundleError} />}
      {operationError && <ErrorLine code={operationError} />}
      <JobNotice job={job} pollError={pollError} />
    </section>
    <div className="document-grid">
      <section className="document-list" aria-label="Активные документы">
        <h2>Активные документы</h2>
        <div className="document-filter">
          <label htmlFor="document-filter">Фильтр документов</label>
          <input id="document-filter" type="search" data-testid="document-filter"
            placeholder="Название, идентификатор или версия" value={documentFilter}
            onChange={(event) => setDocumentFilter(event.target.value)} />
          {documents && !documentError && <p className="muted" aria-live="polite">Найдено: {visibleDocuments.length} из {documents.length}</p>}
        </div>
        {documentError ? <ErrorLine code={documentError} /> : documents === null ? <p className="muted" role="status">Загружаем документы…</p> :
          documents.length === 0 ? <p className="muted">В активном снимке нет документов.</p> : visibleDocuments.length === 0 ? <p className="muted">По фильтру ничего не найдено.</p> : <ul>
            {visibleDocuments.map((document) => <li key={document.document_id}>
              <button type="button" data-testid={/quickstart/i.test(document.document_id) ? "document-quickstart" : "document-item"} data-document-id={document.document_id}
                aria-pressed={document.document_id === detailDocument?.document_id}
                onClick={() => { setSelected(document); setConfirmation(false); }}>
                <strong>{document.title}</strong><span>{document.version} · {document.chunk_count} фрагм.</span>
              </button>
            </li>)}
          </ul>}
      </section>
      {detailDocument ? <DocumentDetail key={detailDocument.document_id} document={detailDocument} revision={revision} active={Boolean(activeDocument)} /> :
        <div className="document-detail empty-detail"><p className="muted">Выберите документ, чтобы посмотреть версии и фрагменты.</p></div>}
    </div>
  </main>;
}

function ModelForm({ status, locked, save }: { status: Status; locked: boolean; save: (value: Models) => void }) {
  const [settings, setSettings] = useState(status.settings);
  const embeddingChanged = settings.embedding_model !== status.settings.embedding_model;
  const changed = embeddingChanged || settings.answer_model !== status.settings.answer_model;
  const answerOptions = [...new Set([status.settings.answer_model, ...status.available_models.answer])];
  const embeddingOptions = [...new Set([status.settings.embedding_model, ...status.available_models.embedding])];

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (changed && !locked) save(settings);
  }

  return <form className="model-form" onSubmit={submit}>
    <div className="model-field">
      <label htmlFor="answer-model">Модель ответов</label>
      <p id="answer-model-help">Формирует ответ по выбранным фрагментам.</p>
      <select data-testid="answer-model" id="answer-model" aria-describedby="answer-model-help"
        value={settings.answer_model} disabled={locked} onChange={(event) => setSettings({ ...settings, answer_model: event.target.value })}>
        {answerOptions.map((value) => <option key={value} value={value}>{value}</option>)}
      </select>
    </div>
    <div className="model-field">
      <label htmlFor="embedding-model">Модель embeddings</label>
      <p id="embedding-model-help">Строит векторы для поиска. Смена модели запускает переиндексацию.</p>
      <select data-testid="embedding-model" id="embedding-model" aria-describedby="embedding-model-help"
        value={settings.embedding_model} disabled={locked} onChange={(event) => setSettings({ ...settings, embedding_model: event.target.value })}>
        {embeddingOptions.map((value) => <option key={value} value={value}>{value}</option>)}
      </select>
    </div>
    <div className="settings-actions">
      <button type="submit" className="button primary" data-testid="save-settings" disabled={!changed || locked}>
        {embeddingChanged ? "Сохранить и переиндексировать" : "Сохранить модели"}
      </button>
    </div>
  </form>;
}

export function Settings({ status, locked, job, pollError, operationError, save }: {
  status: Status | null;
  locked: boolean;
  job: Job | null;
  pollError: string | null;
  operationError: string | null;
  save: (value: Models) => void;
}) {
  return <main className="workspace admin-layout settings-layout" data-testid="settings-view" id="main">
    <div className="page-heading"><h1>Настройки</h1><p>Модели OpenAI для генерации ответа и семантического поиска.</p></div>
    {status ? <>
      <p className={status.key_configured ? "connection-note" : "message message-warning"}>
        <span className="status-dot" aria-hidden="true" /> {status.key_configured ? "Ключ OpenAI настроен на сервере" : "Ключ OpenAI не настроен на сервере"}
      </p>
      <ModelForm key={`${status.settings.answer_model}:${status.settings.embedding_model}`} status={status} locked={locked} save={save} />
    </> : <p className="muted" role="status">Загружаем настройки…</p>}
    {operationError && <ErrorLine code={operationError} />}
    <JobNotice job={job} pollError={pollError} />
  </main>;
}
