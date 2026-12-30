import { useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import { errorCode, faultText, request, sourceHref } from "./api";
import type { QueryResult } from "./api";
import { mountGraphScene } from "./knowledge-map-scene";
import type { GraphEdge, GraphNode, GraphScene, SceneMarks } from "./knowledge-map-scene";
import "./knowledge-map.css";
import { Icon } from "./icons";

type GraphData = {
  snapshot_id: number | null;
  candidate_snapshot_id: number | null;
  generation_id: string | null;
  corpus_update_pending: boolean;
  coverage: null;
  counts: { documents: number; sections: number; chunks: number; duplicates: number };
  areas: { id: string; label: string; documents: number }[];
  nodes: GraphNode[];
  edges: GraphEdge[];
};

type Props = {
  result: QueryResult | null;
  pending: boolean;
  ask: (question: string) => void;
  locked: boolean;
  revision?: number;
  requestError?: string | null;
  onDocumentHistory?: (documentId: string) => void;
};

const metrics = [
  ["documents", "Документы"], ["sections", "Разделы"], ["chunks", "Фрагменты"],
  ["duplicates", "Точные дубли"], ["coverage", "Покрытие"],
] as const;

const kindLabels = { document: "Документ", section: "Раздел", chunk: "Фрагмент" };
const kindOrder = { document: 0, section: 1, chunk: 2 };
const legend = [
  ["contains", "Принадлежность"], ["duplicate", "Точный дубль"],
  ["retrieved", "Найдено Vector / BM25"], ["context", "Итоговый контекст RRF"],
] as const;

function originHref(node: GraphNode) {
  const href = sourceHref(node.source_locator);
  if (!href) return undefined;
  const url = new URL(href);
  if (!/^\/nousresearch\/hermes-agent\/blob\/[a-f0-9]{40}\//i.test(url.pathname)) return undefined;
  return href;
}

function nodeSourceLabel(kind: GraphNode["kind"]) {
  if (kind === "document") return "Документ на GitHub";
  if (kind === "section") return "Раздел на GitHub";
  return "Строки на GitHub";
}

function MapAnswer({ result }: { result: QueryResult }) {
  const status = { answered: "Ответ получен", insufficient: "Недостаточно сведений", error: "Ошибка запроса" };
  return <details className="kc-map-answer">
    <summary>{status[result.status]}</summary>
    <div>
      <p className="kc-map-answer-question">{result.question}</p>
      {result.answer && <p className="kc-map-answer-body">{result.answer}</p>}
      {result.error && <p className="kc-map-error" role="alert">{faultText(result.error)}</p>}
      {result.sources.length > 0 && <ul aria-label="Источники ответа">
        {result.sources.map((source) => {
          const href = sourceHref(source.source_locator);
          const label = source.section_path.join(" › ") || source.document_id;
          return <li key={source.chunk_id}>
            {href ? <a href={href} target="_blank" rel="noopener noreferrer">{label} ↗</a> : label}
          </li>;
        })}
      </ul>}
    </div>
  </details>;
}

export function KnowledgeMap({ result, pending, ask, locked, revision, requestError, onDocumentHistory }: Props) {
  const [graph, setGraph] = useState<GraphData | null>(null);
  const [graphError, setGraphError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [area, setArea] = useState("all");
  const [selectedId, setSelectedId] = useState<string>();
  const [sceneState, setSceneState] = useState<"loading" | "ready" | "unavailable">("loading");
  const [systemReduced, setSystemReduced] = useState(() => matchMedia("(prefers-reduced-motion: reduce)").matches);
  const [motionOverride, setMotionOverride] = useState<boolean>();
  const [question, setQuestion] = useState("");
  const canvasHost = useRef<HTMLDivElement>(null);
  const labelHost = useRef<HTMLDivElement>(null);
  const scene = useRef<GraphScene>(null);
  const reduced = motionOverride ?? systemReduced;

  useEffect(() => {
    const controller = new AbortController();
    setGraph(null);
    setGraphError(null);
    void request<GraphData>("/graph", { signal: controller.signal }).then((next) => {
      if (controller.signal.aborted) return;
      setArea((previous) => next.areas.some((entry) => entry.id === previous) ? previous : "all");
      setGraph(next);
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) setGraphError(errorCode(error));
    });
    return () => controller.abort();
  }, [revision, reload]);

  useEffect(() => {
    const preference = matchMedia("(prefers-reduced-motion: reduce)");
    const change = () => setSystemReduced(preference.matches);
    preference.addEventListener("change", change);
    return () => preference.removeEventListener("change", change);
  }, []);

  const visibleNodes = useMemo(() => (graph?.nodes ?? [])
    .filter((node) => area === "all" || node.area === area)
    .sort((a, b) => kindOrder[a.kind] - kindOrder[b.kind]), [graph, area]);
  const selected = visibleNodes.find((node) => node.id === selectedId) ?? visibleNodes[0];
  const snapshot = result?.diagnostics.snapshot;
  const matches = Boolean(graph?.generation_id && snapshot?.snapshot_id === graph.snapshot_id &&
    snapshot.vector_generation_id === graph.generation_id && snapshot.bm25_generation_id === graph.generation_id);
  const { retrieved, context } = useMemo(() => {
    const retrieved = new Set<string>();
    const context = new Set<string>();
    if (matches && result && graph) {
      const chunkIds = new Set(graph.nodes.filter((node) => node.kind === "chunk").map((node) => node.id));
      for (const hit of [...result.diagnostics.vector.hits, ...result.diagnostics.bm25.hits]) {
        if (chunkIds.has(hit.chunk_id)) retrieved.add(hit.chunk_id);
      }
      for (const chunk of result.diagnostics.final_context) {
        if (chunkIds.has(chunk.chunk_id)) context.add(chunk.chunk_id);
      }
    }
    return { retrieved, context };
  }, [matches, result, graph]);
  const marks = useMemo<SceneMarks>(() => ({ selected: selected?.id, retrieved, context }), [selected?.id, retrieved, context]);
  const currentControls = useRef({ marks, reduced });
  currentControls.current = { marks, reduced };

  useEffect(() => {
    const host = canvasHost.current;
    const labels = labelHost.current;
    setSceneState("loading");
    if (!graph || !host || !labels || !visibleNodes.length) return;
    try {
      scene.current = mountGraphScene(host, labels, visibleNodes, graph.edges, graph.areas.map(({ id }) => id), {
        marks: currentControls.current.marks,
        reducedMotion: currentControls.current.reduced,
        pick: setSelectedId,
        ready: (value) => setSceneState(value ? "ready" : "unavailable"),
      });
    } catch {
      setSceneState("unavailable");
    }
    return () => {
      scene.current?.dispose();
      scene.current = null;
    };
  }, [graph, visibleNodes]);

  useEffect(() => scene.current?.setMarks(marks), [marks]);
  useEffect(() => scene.current?.setReducedMotion(reduced), [reduced]);

  const mode = pending ? "pending" : !result ? "idle" : matches ? "matched" : "mismatch";
  const source = selected ? originHref(selected) : undefined;
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const value = question.trim();
    if (value && !pending && !locked && value.length <= 2000) {
      ask(value);
      setQuestion("");
    }
  }

  return <main id="main" className="kc-map" data-testid="knowledge-map" data-reduced-motion={reduced}>
    <div className="kc-map-inner">
      <header className="kc-map-heading">
        <div>
          <h1>Интеллект-центр</h1>
          <p>Карта знаний Hermes Agent</p>
        </div>
        {graph?.snapshot_id != null && <div className="kc-map-snapshot"
          title={`На карте показано только активное поколение ${graph.generation_id ?? "индекса"}.`}>
          <span className="kc-map-status-light" aria-hidden="true" />
          <span>Активный снимок <strong>#{graph.snapshot_id}</strong></span>
        </div>}
      </header>

      <dl className="kc-map-metrics" aria-label="Показатели учебной базы">
        {metrics.map(([key, label]) => <div key={key} data-graph-metric={key}>
          <dt>{label}</dt>
          <dd>{key === "coverage" ? "не оценено" : (graph?.counts[key]?.toLocaleString("ru-RU") ?? "—")}</dd>
        </div>)}
      </dl>

      {graphError && <p className="kc-map-error kc-map-banner" role="alert">
        {faultText(graphError)} <button type="button" onClick={() => setReload((value) => value + 1)}>Повторить</button>
      </p>}
      {graph?.corpus_update_pending && <p className="kc-map-banner" role="status">
        {graph.generation_id ? "Карта показывает снимок активного поискового поколения. Изменения корпуса ожидают индексации." :
          "Карта появится после первой индексации корпуса."}
      </p>}

      <div className="kc-map-search">
        <form onSubmit={submit}>
          <label htmlFor="graph-query" className="sr-only">Вопрос по базе Hermes Agent</label>
          <input id="graph-query" data-testid="graph-query-input" type="search" placeholder="Вопрос по базе Hermes Agent"
            maxLength={2000} value={question} onChange={(event) => setQuestion(event.target.value)} />
          <button type="submit" data-testid="graph-query-submit" disabled={pending || locked || !question.trim()}>
            {pending ? "Идёт поиск…" : "Найти в базе"} <Icon name="search" size={17} />
          </button>
        </form>
        {requestError && <p className="kc-map-error" role="alert">{faultText(requestError)}</p>}
        {result && <MapAnswer result={result} />}
      </div>

      <div className="kc-map-grid">
        <section className="kc-map-panel" aria-labelledby="graph-heading">
          <header className="kc-map-toolbar">
            <div className="kc-map-graph-name"><span className="kc-map-axis" aria-hidden="true"><Icon name="network" size={20} /></span><h2 id="graph-heading">Граф знаний</h2></div>
            <label className="kc-map-filter"><span>Область</span>
              <select data-testid="graph-filter" value={area} onChange={(event) => {
                setSelectedId(undefined);
                setArea(event.target.value);
              }} disabled={!graph?.areas.length}>
                <option value="all">Все области</option>
                {graph?.areas.map((entry) => <option key={entry.id} value={entry.id}>{entry.label}</option>)}
              </select>
            </label>
          </header>
          <div className="kc-map-viewport" data-testid="graph-viewport" data-scene-state={sceneState}>
            <div className="kc-map-canvas" ref={canvasHost} />
            <div className="kc-map-world-labels" aria-hidden="true" ref={labelHost} />
            {(!graph && !graphError) && <p className="kc-map-viewport-status" role="status">Загружаем снимок…</p>}
            {graph && !visibleNodes.length && <p className="kc-map-viewport-status" role="status">
              {graph.corpus_update_pending && !graph.generation_id ? "Ожидаем индекс…" : "В снимке нет узлов."}
            </p>}
            {graph && visibleNodes.length > 0 && sceneState === "unavailable" && <p className="kc-map-viewport-status" role="status">
              3D недоступно. Узлы и источники можно открыть в списке.
            </p>}
            <div className="kc-map-camera" aria-label="Управление камерой">
              <button type="button" aria-label="Приблизить" title="Приблизить" disabled={sceneState !== "ready"}
                data-testid="graph-zoom-in" onClick={() => scene.current?.zoom(1.27)}><Icon name="plus" size={18} /></button>
              <button type="button" aria-label="Отдалить" title="Отдалить" disabled={sceneState !== "ready"}
                data-testid="graph-zoom-out" onClick={() => scene.current?.zoom(1 / 1.27)}><Icon name="minus" size={18} /></button>
              <button type="button" aria-label="Сбросить вид" title="Сбросить вид" disabled={sceneState !== "ready"}
                data-testid="graph-reset" onClick={() => scene.current?.reset()}><Icon name="reset" size={18} /></button>
            </div>
            <div className="kc-map-viewport-footer">
              {graph && <span>Узлов в области · {visibleNodes.length.toLocaleString("ru-RU")}</span>}
              <label><input type="checkbox" data-testid="graph-reduced-motion" checked={reduced}
                onChange={(event) => setMotionOverride(event.target.checked)} /> Меньше движения</label>
            </div>
          </div>
          <ul className="kc-map-legend" data-testid="graph-legend" aria-label="Условные обозначения">
            {legend.map(([kind, label]) => <li key={kind} data-legend-kind={kind}><i aria-hidden="true" />{label}</li>)}
          </ul>
        </section>

        <aside className="kc-map-sidebar" aria-label="Данные карты">
          <section className="kc-map-selection" aria-labelledby="graph-node-heading">
            <header><h2 id="graph-node-heading">Выбранный узел</h2>{selected && <span>{kindLabels[selected.kind]}</span>}</header>
            {selected ? <>
              <h3 title={selected.label}>{selected.label}</h3>
              {selected.section_path.length > 1 && <p className="kc-map-breadcrumb">{selected.section_path.join(" › ")}</p>}
              <dl className="kc-map-node-metadata">
                <div><dt>Версия</dt><dd><code data-testid="graph-node-version">{selected.version}</code></dd></div>
                {selected.token_estimate !== undefined && <div><dt>Токены (оценка)</dt><dd>{selected.token_estimate}</dd></div>}
              </dl>
              <div className="kc-map-node-actions">
                {source ? <a className="kc-map-source" data-testid="graph-node-source" href={source} target="_blank" rel="noopener noreferrer">
                  {nodeSourceLabel(selected.kind)} <span aria-hidden="true">↗</span>
                </a> : <p data-testid="graph-node-source">Проверяемая ссылка отсутствует.</p>}
                {onDocumentHistory && <button type="button" data-testid="graph-node-history"
                  onClick={() => onDocumentHistory(selected.document_id)}>История версий</button>}
              </div>
            </> : <p className="kc-map-breadcrumb">Выберите узел на карте или в списке.</p>}
          </section>
          <section className="kc-map-node-list" aria-labelledby="graph-nodes-heading">
            <h2 id="graph-nodes-heading">Узлы карты</h2>
            <ul>
              {visibleNodes.map((node) => <li key={node.id}>
                <button type="button" data-testid="graph-node-select" data-node-id={node.id} data-kind={node.kind}
                  data-highlight={context.has(node.id) ? "context" : retrieved.has(node.id) ? "retrieved" : "none"}
                  data-retrieved={retrieved.has(node.id)} data-context={context.has(node.id)}
                  title={node.label} aria-label={`${node.label}, ${kindLabels[node.kind]}`} aria-pressed={selected?.id === node.id}
                  onClick={() => setSelectedId(node.id)}>
                  <span className="kc-map-node-symbol" aria-hidden="true" />
                  <span>{node.label}</span>
                </button>
              </li>)}
            </ul>
          </section>
          <section className="kc-map-highlights" data-testid="graph-highlight" data-mode={mode}
            data-retrieved-count={retrieved.size} data-context-count={context.size} aria-live="polite">
            <h2>Подсветка поиска</h2>
            {matches && result ? <>
              <p className="kc-map-last-question">{result.question}</p>
              <dl>
                <div><dt>Vector / BM25</dt><dd>{retrieved.size}</dd></div>
                <div><dt>Контекст RRF</dt><dd>{context.size}</dd></div>
              </dl>
              <code title={result.request_id}>{result.request_id}</code>
            </> : <p>{result && graph ? "Поиск выполнен по другому поколению индекса." : "Задайте вопрос, чтобы увидеть найденные фрагменты."}</p>}
            {pending && <p>Обрабатываем новый вопрос…</p>}
          </section>
        </aside>
      </div>

    </div>
  </main>;
}
