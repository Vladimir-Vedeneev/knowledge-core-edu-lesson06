export type Models = { answer_model: string; embedding_model: string };

export type Corpus = {
  snapshot_id: number | null;
  document_count: number;
  chunk_count: number;
  index_status: string;
  vector_generation_id?: string | null;
  bm25_generation_id?: string | null;
};

export type Job = {
  id: string;
  kind: string;
  state: "queued" | "running" | "succeeded" | "failed";
  phase: string;
  error?: string | null;
};

export type Status = {
  settings: Models;
  available_models: { answer: string[]; embedding: string[] };
  corpus: Corpus;
  job: Job | null;
  key_configured: boolean;
};

export type DocumentMetadata = {
  document_id: string;
  title: string;
  version: string;
  source_uri: string;
  retrieved_at: string;
  license: string;
  commit: string;
  chunk_count: number;
};

export type DocumentVersion = DocumentMetadata & {
  storage_version_id: number;
  active: boolean;
  snapshot_ids: number[];
};

export type Source = {
  chunk_id: string;
  document_id: string;
  section_path: string[];
  source_locator: string;
  version: string;
};

export type Chunk = Source & { text: string; ordinal: number; token_estimate: number };
export type Hit = Source & { rank: number; score: number };
export type ContextChunk = Hit & {
  text: string;
  token_estimate: number;
  channel_ranks: { vector?: number; bm25?: number };
};

type Step = { state: "ok" | "error" | "not_run"; error?: string; elapsed_ms?: number };

export type Channel = Step & {
  hits: Hit[];
  query?: string;
  translation?: string | null;
  translation_error?: string | null;
};

export type Decision = {
  claim_id: number;
  action: "keep" | "revise" | "drop";
  reason: string;
};

export type Verification = Step & {
  model?: string;
  verdict?: "answered" | "insufficient";
  draft_claims?: number;
  final_claims?: number;
  decisions?: Decision[];
};

export type QueryResult = {
  request_id: string;
  question: string;
  status: "answered" | "insufficient" | "error";
  answer: string;
  error?: string;
  sources: Source[];
  diagnostics: {
    answer_model: string;
    embedding_model: string;
    elapsed_ms: number;
    generation_ms?: number;
    snapshot?: Corpus;
    reason?: string;
    vector: Channel;
    bm25: Channel;
    final_context: ContextChunk[];
    verification: Verification;
  };
};

const errors: Record<string, string> = {
  authentication: "OpenAI отклонил проверку подлинности. Проверьте серверную настройку ключа.",
  busy: "Дождитесь завершения текущего обновления.",
  connection: "Локальный сервер не смог соединиться с OpenAI.",
  embedding_invalid: "Получены несовместимые векторы.",
  forbidden_request: "Запрос отклонён локальным сервером.",
  incomplete_verification: "Проверены не все утверждения.",
  index_changed: "Активное поколение изменилось. Повторите операцию.",
  index_corrupt: "Гибридный индекс не прошёл проверку целостности.",
  index_empty: "В активном поисковом индексе нет документов.",
  index_model_mismatch: "Векторный индекс несовместим с выбранной моделью. Запустите переиндексацию.",
  index_pending: "Гибридный индекс ещё строится.",
  invalid_answer: "Модель вернула некорректный ответ.",
  invalid_bundle: "Пакет не прошёл проверку.",
  invalid_document_id: "Не удалось распознать документ.",
  invalid_host: "Откройте приложение по локальному адресу, указанному при запуске.",
  invalid_origin: "Локальный сервер отклонил запрос с другого адреса.",
  invalid_question: "Введите допустимый вопрос длиной до 2000 символов. Закрытые пути и учётные данные запрещены.",
  invalid_request: "Сервер отклонил параметры запроса.",
  invalid_response: "OpenAI вернул данные в неожиданном формате.",
  invalid_verification: "Модель проверки вернула некорректный результат.",
  job_in_progress: "Дождитесь завершения текущего обновления.",
  job_not_found: "На локальном сервере больше нет сведений об этой операции.",
  missing_api_key: "Ключ OpenAI не настроен на сервере.",
  network_error: "Не удалось связаться с локальным сервером. Проверьте, запущено ли приложение.",
  operation_in_progress: "Дождитесь завершения текущего ответа или обновления базы и повторите запрос.",
  permission_denied: "OpenAI ограничил доступ к выбранной модели.",
  rate_limit: "OpenAI ограничил частоту запросов. Повторите позже.",
  request_failed: "OpenAI не смог обработать запрос.",
  search_channel_failed: "Один из каналов поиска завершился с ошибкой. Причина указана в диагностике.",
  settings_invalid: "Сервер не смог прочитать настройки моделей.",
  settings_write_failed: "Сервер не смог сохранить настройки моделей.",
  timeout: "Превышено время ожидания ответа OpenAI.",
  unavailable: "OpenAI временно недоступен.",
  unconfirmed_citation: "Модель указала источник, который не удалось подтвердить.",
  vector_search_failed: "Векторный поиск завершился с ошибкой.",
  verification_failed: "Проверка утверждений завершилась с ошибкой. Ответ не опубликован.",
};

export function faultText(code?: string | null): string {
  if (code && Object.hasOwn(errors, code)) return errors[code];
  return "Не удалось выполнить запрос.";
}

export class ApiError extends Error {
  constructor(readonly code: string) {
    super(faultText(code));
  }
}

function responseError(payload: unknown, status: number): ApiError {
  if (payload && typeof payload === "object") {
    const data = payload as { error?: unknown; detail?: unknown; code?: unknown };
    const detail = data.detail as { code?: unknown; error?: unknown } | undefined;
    for (const field of [data.error, data.code, detail?.error, detail?.code, data.detail]) {
      if (typeof field === "string" && /^[a-z][a-z0-9_]{0,63}$/.test(field)) return new ApiError(field);
    }
  }
  return new ApiError(`http_${status}`);
}

export function errorCode(error: unknown): string {
  return error instanceof ApiError ? error.code : "network_error";
}

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, { cache: "no-store", ...options });
  } catch (error) {
    if (options?.signal?.aborted) throw error;
    throw new ApiError("network_error");
  }
  const payload: unknown = await response.json().catch(() => null);
  const queryError = path === "/query" && payload && typeof payload === "object" && "diagnostics" in payload;
  if ((!response.ok && !queryError) || payload === null) throw responseError(payload, response.status);
  return payload as T;
}

export function jsonBody(method: "POST" | "PUT", body: object): RequestInit {
  return { method, credentials: "same-origin", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export function sectionName(source: Source): string {
  return source.section_path.join(" › ");
}

export function sourceHref(value: string): string | undefined {
  try {
    const url = new URL(value);
    if (url.origin === "https://github.com" && !url.username && !url.password &&
        url.pathname.toLowerCase().startsWith("/nousresearch/hermes-agent/")) return url.href;
  } catch {
    return undefined;
  }
  return undefined;
}

export function jobIsActive(job: Job | null): boolean {
  return job !== null && (job.state === "queued" || job.state === "running");
}
