import { access, mkdir, open, readFile, stat, writeFile } from 'node:fs/promises'
import { randomUUID } from 'node:crypto'
import { createRequire } from 'node:module'
import { isAbsolute, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'

const root = fileURLToPath(new URL('../', import.meta.url))
const require = createRequire(join(root, 'frontend', 'package.json'))
const questionSet = join(root, 'evaluation', 'RAG-01', 'questions.jsonl')
const acceptanceScreens = ['chat.png', 'diagnostics.png', 'documents.png', 'settings.png', 'unknown.png', 'channel-error.png']
const mutationScreens = ['documents-replaced.png', 'settings-reindexed.png', 'chat-reindexed.png']
const navigationScreens = ['documents.png', 'settings.png']
const baselineIds = Array.from({ length: 10 }, (_, index) => `Q${String(index + 1).padStart(2, '0')}`)
const homeworkScreens = baselineIds.flatMap((id) => [`${id}-answer.png`, `${id}-diagnostics.png`])
const graphScreens = ['map.png', 'map-narrow.png']
const mutationDocument = 'remote-config'
const initialBundle = 'remote-config-v1-1-2'
const initialVersion = 'v1.1.2'
const mutationBundle = 'remote-config-v1-0-2'
const mutationVersion = 'v1.0.2'
const originalEmbedding = 'text-embedding-3-small'
const replacementEmbedding = 'text-embedding-3-large'
const privateReference = /_private_corporate|(?:data|storage)[/\\]+corporate(?:[/\\]|$)|\bfile:[/\\]/i
const credential = /-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_\w{30,}|github_pat_\w{30,}|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{35}|xox[baprs]-[A-Za-z0-9-]{20,})\b/g
const assignment = /\b(?:[A-Z0-9_]+_)?(?:api[_ -]?key|token|password|secret)["']?\s*[:=]\s*["']?([A-Za-z0-9._/+\-=]{12,})/gi
const safeExamples = new Set([
  'sk-or-v1-xxxxxxxxxxxx', 'sk-or-v1-your-second-key', 'sk-ant-api03-your-second-key',
  'sk-together-second-key', 'your-api-key', 'your_api_key', 'your-token', 'your_token', 'your-password',
  'your_password', 'your-secret', 'your_secret', 'xxxxxxxxxxxx',
])

class AcceptanceError extends Error {}

function check(condition, reason) {
  if (!condition) throw new AcceptanceError(reason)
}

function cleanText(text) {
  return text.replace(/\s+/g, ' ').trim()
}

function checkPublic(text) {
  check(!privateReference.test(text), 'private_reference_detected')
  for (const [token] of text.matchAll(credential)) {
    check(safeExamples.has(token.toLowerCase()), 'credential_like_text_detected')
  }
  for (const [, value] of text.matchAll(assignment)) {
    check(safeExamples.has(value.toLowerCase()), 'credential_like_value_detected')
  }
}

async function exists(path) {
  try {
    await access(path)
    return true
  } catch (error) {
    if (error.code === 'ENOENT') return false
    throw error
  }
}

async function browserPath(explicit) {
  if (explicit) {
    check(isAbsolute(explicit) && !privateReference.test(explicit), 'invalid_browser_path')
    check(await exists(explicit) && (await stat(explicit)).isFile(), 'browser_executable_missing')
    return explicit
  }

  const installed = [
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
  ]
  for (const path of installed) {
    if (await exists(path)) return path
  }
  throw new AcceptanceError('browser_missing_use_explicit_path')
}

function readOptions() {
  const { values } = parseArgs({ options: {
    base: { type: 'string' }, stage: { type: 'string' },
    browser: { type: 'string' }, run: { type: 'string' },
  } })
  check(['rag04', 'rag04-mutations', 'rag04-navigation', 'rag05', 'rag08', 'rag08-visual'].includes(values.stage), 'invalid_stage')
  check(/^http:\/\/127\.0\.0\.1:[1-9]\d{0,4}\/?$/.test(values.base ?? ''), 'invalid_loopback_base')
  check(!values.run || /^[a-z0-9][a-z0-9_-]{0,63}$/.test(values.run), 'invalid_run_slug')
  return { base: new URL(values.base), browser: values.browser, run: values.run, stage: values.stage }
}

async function readBaseline() {
  const content = await readFile(questionSet, 'utf8')
  return content.split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line))
}

async function pinnedCase(id) {
  const cases = await readBaseline()
  const selected = cases.find((candidate) => candidate.question_id === id)
  check(selected, 'pinned_question_missing')
  checkPublic(selected.question)
  return selected
}

async function capture(page, output, name) {
  checkPublic(await page.locator('body').innerText())
  const controlValues = await page.locator('input, textarea, select').evaluateAll(
    (controls) => controls.map((control) => control.value).join('\n'),
  )
  checkPublic(controlValues)
  const screenshot = await page.screenshot({ animations: 'disabled', fullPage: true })
  await writeFile(join(output, name), screenshot, { flag: 'wx' })
}

function apiResponse(origin, method, path) {
  return (response) => {
    const url = new URL(response.url())
    return url.origin === origin && url.pathname === path && response.request().method() === method
  }
}

async function visibleStatus(container, testId, state) {
  const status = container.getByTestId(testId)
  await status.waitFor({ state: 'visible' })
  check(await status.getAttribute('data-status') === state, `${testId}_state_mismatch`)
  check(cleanText(await status.innerText()), `${testId}_empty`)
}

async function retrievalPanel(page, tabId, panelId, hits, { status, exactText = false } = {}) {
  await page.getByTestId(tabId).click()
  const panel = page.getByTestId(panelId)
  await panel.waitFor({ state: 'visible' })
  if (status) await visibleStatus(page.getByTestId('diagnostics'), status, 'ok')

  const rows = panel.getByTestId('diagnostic-row')
  check(hits.length > 0 && await rows.count() === hits.length, `${panelId}_row_count`)
  for (const [index, hit] of hits.entries()) {
    const row = rows.nth(index)
    const details = row.locator('details')
    const expand = exactText && await details.getAttribute('open') === null
    if (expand) await details.locator('summary').click()
    const text = await row.innerText()
    check(await row.isVisible() && text.includes(hit.chunk_id) && text.includes(hit.version), `${panelId}_displayed_hit`)
    check(Number(await row.getAttribute('data-rank')) === hit.rank
      && Number(await row.getAttribute('data-score')) === hit.score, `${panelId}_score_or_rank_mismatch`)
    if (exactText) {
      const contextText = row.getByTestId('diagnostic-text')
      check(await contextText.isVisible() && await contextText.textContent() === hit.text, `${panelId}_text_mismatch`)
    }
    if (expand) await details.locator('summary').click()
  }
  return hits.map(({ chunk_id, rank, score, document_id, version }) => ({
    chunk_id, rank, score, document_id, version,
  }))
}

function sameSource(left, right) {
  return left.chunk_id === right.chunk_id && left.document_id === right.document_id
    && JSON.stringify(left.section_path) === JSON.stringify(right.section_path)
}

async function assertSourceLinks(page, result) {
  const sources = page.getByTestId('chat-result').first().getByTestId('sources')
  await sources.waitFor({ state: 'visible' })
  const links = sources.getByTestId('source-link')
  check(await links.count() === result.sources.length, 'source_count_mismatch')

  const contextIds = new Set(result.diagnostics.final_context.map((hit) => hit.chunk_id))
  const citedIds = new Set(result.claims.flatMap((claim) => claim.evidence.map((evidence) => evidence.chunk_id)))
  check(citedIds.size === result.sources.length, 'citation_count_mismatch')
  for (const [index, source] of result.sources.entries()) {
    const sourceUrl = new URL(source.source_locator)
    check(sourceUrl.origin === 'https://github.com' && sourceUrl.pathname.startsWith('/NousResearch/hermes-agent/blob/'), 'source_outside_approved_repository')
    check(contextIds.has(source.chunk_id) && citedIds.has(source.chunk_id), 'source_not_supported_by_context')
    const link = links.nth(index)
    check(await link.isVisible() && await link.getAttribute('href') === source.source_locator, 'displayed_source_mismatch')
    const row = link.locator('xpath=ancestor::li[1]')
    check(await row.getAttribute('data-version') === source.version && (await row.innerText()).includes(source.version), 'displayed_source_version_mismatch')
    check(await link.getAttribute('target') === '_blank', 'source_target_missing')
    const rel = (await link.getAttribute('rel') ?? '').split(/\s+/)
    check(rel.includes('noopener') && rel.includes('noreferrer'), 'source_target_flags_missing')
  }
  return links
}

async function assertSources(page, result, selected, interceptSource) {
  const links = await assertSourceLinks(page, result)
  const expected = selected.expected_sources[0]
  const index = result.sources.findIndex((source) => sameSource(source, expected))
  check(index >= 0, 'pinned_source_missing')
  const target = result.sources[index].source_locator
  const intercepted = interceptSource(target)
  const [popup] = await Promise.all([page.waitForEvent('popup'), links.nth(index).click()])
  try {
    await popup.waitForURL(target)
    check(intercepted(), 'source_destination_not_intercepted')
  } finally {
    await popup.close()
  }
  return { citations: result.sources, clicked_destination: target, destination_intercepted_locally: true }
}

async function askThroughUi(page, origin, question, evidence, expectedStatus = 'answered', onResult, mapSearch = false) {
  checkPublic(question)
  evidence.question = question
  evidence.phase = 'query'
  evidence.search_view = mapSearch ? 'map' : 'chat'
  if (mapSearch) {
    await page.getByTestId('nav-map').click()
    await page.getByTestId('graph-viewport').waitFor({ state: 'visible' })
  }
  await page.getByTestId(mapSearch ? 'graph-query-input' : 'question-input').fill(question)
  const pending = page.waitForResponse(apiResponse(origin, 'POST', '/api/query'), { timeout: 180_000 })
  const submit = page.getByTestId(mapSearch ? 'graph-query-submit' : 'ask-button')
  const [response] = await Promise.all([
    pending,
    submit.click().then(() => (mapSearch ? submit.filter({ hasText: 'Идёт поиск' }) : page.getByTestId('query-loading')).waitFor({ state: 'visible' })),
  ])
  evidence.http_status = response.status()
  check(response.request().postDataJSON().question === question, 'query_payload_mismatch')
  if (!onResult) check(response.ok(), 'query_http_failure')
  const result = await response.json()
  checkPublic(JSON.stringify(result))
  onResult?.(result)
  check(response.ok(), 'query_http_failure')
  check(result.question === question && /^[a-f0-9]{32}$/.test(result.request_id), 'query_response_mismatch')
  check(result.status === expectedStatus, 'query_status_mismatch')

  if (mapSearch) {
    evidence.phase = 'map_query_result'
    const map = page.getByTestId('knowledge-map')
    const highlights = map.locator('[data-testid="graph-highlight"][data-mode="matched"]')
    await highlights.getByText(result.request_id, { exact: true }).waitFor({ state: 'visible' })
    const visibleRows = await map.getByTestId('graph-node-select').evaluateAll((rows) => rows.map((row) => row.dataset))
    const retrieved = [...new Set([...result.diagnostics.vector.hits, ...result.diagnostics.bm25.hits].map((hit) => hit.chunk_id))]
    const context = result.diagnostics.final_context.map((hit) => hit.chunk_id)
    check(sameIds(visibleRows.filter((row) => row.retrieved === 'true').map((row) => row.nodeId), retrieved)
      && sameIds(visibleRows.filter((row) => row.context === 'true').map((row) => row.nodeId), context), 'map_query_highlighted_ids_mismatch')
    await map.locator('.kc-map-answer summary').click()
    const displayed = map.locator('.kc-map-answer-body')
    await displayed.waitFor({ state: 'visible' })
    check(cleanText(await displayed.innerText()) === cleanText(result.answer), 'map_displayed_answer_mismatch')
    evidence.map = { request_id: result.request_id, answer_visible: true, retrieved, final_context: context }
    await page.getByTestId('nav-chat').click()
  }

  evidence.phase = 'chat'
  const chat = page.getByTestId('chat-result').first()
  await chat.waitFor({ state: 'visible' })
  await page.getByTestId('query-loading').waitFor({ state: 'hidden' })
  await visibleStatus(chat, 'query-status', result.status)
  const shownAnswer = await chat.getByTestId('answer-text').innerText()
  check(cleanText(shownAnswer) === cleanText(result.answer), 'displayed_answer_mismatch')
  evidence.chat = { request_id: result.request_id, answer: shownAnswer, status: result.status, loading_seen: true }
  return result
}

async function verifyUnknownAndNetworkError(page, origin, output, evidence, knownQuestion) {
  const unknown = await pinnedCase('RAG-01-Q10')
  evidence.unknown = { question_id: unknown.question_id }
  const result = await askThroughUi(page, origin, unknown.question, evidence.unknown, 'insufficient')
  evidence.phase = 'unknown'
  const chat = page.getByTestId('chat-result').first()
  check(result.sources.length === 0 && result.claims.length === 0, 'unknown_with_claims_or_citations')
  check(await chat.getByTestId('sources').getByTestId('source-link').count() === 0, 'unknown_displays_citations')
  check(/нет достаточного подтверждения/i.test(result.answer), 'unknown_refusal_missing')
  const { vector, bm25, verification } = result.diagnostics
  const diagnostics = page.getByTestId('diagnostics')
  check(cleanText(await diagnostics.getByTestId('diagnostics-question').innerText()).includes(unknown.question), 'unknown_diagnostics_question_mismatch')
  for (const [name, step] of Object.entries({ vector, bm25, verification })) {
    check(step.state === 'ok', 'unknown_diagnostic_step_failed')
    await page.getByTestId(`tab-${name}`).click()
    await visibleStatus(diagnostics, `${name}-status`, step.state)
  }
  check(verification.verdict === 'insufficient' && verification.final_claims === 0, 'unknown_verification_mismatch')
  evidence.unknown.diagnostics = {
    vector_count: vector.hits.length, bm25_count: bm25.hits.length, verification: verification.verdict,
  }
  await capture(page, output, 'unknown.png')

  evidence.phase = 'injected_network_failure'
  const queryUrl = new URL('/api/query', origin).href
  await page.route(queryUrl, (route) => route.abort('failed'), { times: 1 })
  await page.getByTestId('question-input').fill(knownQuestion)
  await Promise.all([
    page.waitForEvent('requestfailed', (request) => request.url() === queryUrl && request.method() === 'POST'),
    page.getByTestId('ask-button').click(),
  ])
  const failed = page.getByTestId('chat-result').first()
  await failed.locator('[data-testid="query-status"][data-status="error"]').waitFor({ state: 'visible' })
  const alert = failed.getByRole('alert')
  await alert.waitFor({ state: 'visible' })
  check((await alert.innerText()).includes('network_error'), 'network_error_not_distinguished')
  check(await failed.getByTestId('answer-text').count() === 0
    && await failed.getByTestId('sources').count() === 0, 'failed_request_displays_answer_or_sources')
  evidence.injected_network_failure = { route: '/api/query', origin: 'playwright_abort', displayed_status: 'error', displayed_error: 'network_error' }
}

async function verifyChannelAndProviderError(page, origin, output, evidence, baseline) {
  const queryUrl = new URL('/api/query', origin).href
  const { generation_ms, best_vector_similarity, ...channelDiagnostics } = baseline.diagnostics
  const controlledResponse = {
    ...baseline, request_id: randomUUID().replaceAll('-', ''), status: 'error', error: 'search_channel_failed',
    answer: '', claims: [], sources: [], diagnostics: {
      ...channelDiagnostics, vector: { state: 'error', error: 'timeout', hits: [] },
      final_context: [], verification: { state: 'not_run' },
    },
  }
  const requestFailure = async (body, status, code) => {
    await page.route(queryUrl, (route) => route.fulfill({ status, json: body }), { times: 1 })
    await page.getByTestId('question-input').fill(baseline.question)
    const [response] = await Promise.all([
      page.waitForResponse(apiResponse(origin, 'POST', '/api/query')),
      page.getByTestId('ask-button').click(),
    ])
    check(response.status() === status, 'injected_http_status_mismatch')
    const errorTurn = page.getByTestId('chat-result').first()
    const alert = errorTurn.getByRole('alert')
    await alert.waitFor({ state: 'visible' })
    check((await alert.innerText()).includes(code), 'injected_error_code_not_visible')
    check(await errorTurn.getByTestId('answer-text').count() === 0
      && await errorTurn.getByTestId('source-link').count() === 0, 'injected_error_shows_answer')
  }
  evidence.phase = 'injected_channel_failure'
  await requestFailure(controlledResponse, 502, 'search_channel_failed')
  const diagnostics = page.getByTestId('diagnostics')
  await page.getByTestId('tab-vector').click()
  await visibleStatus(diagnostics, 'vector-status', 'error')
  await capture(page, output, 'channel-error.png')
  await page.getByTestId('tab-bm25').click()
  await visibleStatus(diagnostics, 'bm25-status', 'ok')
  evidence.injected_channel_failure = { origin: 'playwright_fulfill', http_status: 502, vector: 'error', bm25: 'ok' }
  evidence.phase = 'injected_provider_unavailability'
  await requestFailure({ error: 'missing_api_key' }, 503, 'missing_api_key')
  evidence.injected_provider_unavailability = { origin: 'playwright_fulfill', http_status: 503, displayed_error: 'missing_api_key' }
}

async function verifyRag04(page, origin, output, evidence, interceptSource) {
  const selected = await pinnedCase('RAG-01-Q01')
  evidence.question_id = selected.question_id
  const result = await askThroughUi(page, origin, selected.question, evidence)
  check(result.answer.includes('--continue') && /(?:^|[^\w-])-c(?:[^\w-]|$)/.test(result.answer), 'pinned_answer_missing_commands')
  evidence.sources = await assertSources(page, result, selected, interceptSource)
  await capture(page, output, 'chat.png')

  evidence.phase = 'diagnostics'
  const diag = result.diagnostics
  const diagnostics = page.getByTestId('diagnostics')
  await diagnostics.waitFor({ state: 'visible' })
  check(cleanText(await diagnostics.getByTestId('diagnostics-question').innerText()).includes(selected.question), 'diagnostics_question_mismatch')
  check(diag.vector.state === 'ok' && diag.bm25.state === 'ok', 'retrieval_channel_failure')
  check(diag.verification.state === 'ok' && diag.verification.decisions.length > 0, 'verification_trace_missing')
  const vector = await retrievalPanel(page, 'tab-vector', 'vector-results', diag.vector.hits, { status: 'vector-status' })
  const bm25 = await retrievalPanel(page, 'tab-bm25', 'bm25-results', diag.bm25.hits, { status: 'bm25-status' })
  const finalContext = await retrievalPanel(page, 'tab-context', 'final-context', diag.final_context, { exactText: true })
  check(finalContext.length === new Set(finalContext.map((hit) => hit.chunk_id)).size, 'final_context_duplicate')
  await page.getByTestId('tab-verification').click()
  const verification = page.getByTestId('verification-results')
  await verification.waitFor({ state: 'visible' })
  await visibleStatus(diagnostics, 'verification-status', 'ok')
  const decisions = verification.getByTestId('verification-row')
  check(await decisions.count() === diag.verification.decisions.length, 'verification_row_count')
  for (const row of await decisions.all()) {
    check(await row.isVisible(), 'verification_row_hidden')
  }
  evidence.diagnostics = {
    vector: { state: diag.vector.state, count: vector.length, hits: vector },
    bm25: { state: diag.bm25.state, count: bm25.length, hits: bm25 },
    final_context: { count: finalContext.length, hits: finalContext, displayed_exact_text: true },
    verification: { state: diag.verification.state, count: diag.verification.decisions.length, decisions: diag.verification.decisions },
    elapsed_ms: diag.elapsed_ms,
  }
  await page.getByTestId('tab-context').click()
  await capture(page, output, 'diagnostics.png')
  await verifyUnknownAndNetworkError(page, origin, output, evidence, selected.question)
  await verifyChannelAndProviderError(page, origin, output, evidence, result)
  const activeVersion = result.sources.find((item) => item.document_id === 'quickstart').version
  await verifyNavigation(page, origin, output, evidence, activeVersion, {
    answer_model: diag.answer_model, embedding_model: diag.embedding_model,
  })
}

async function verifyNavigation(page, origin, output, evidence, activeVersion, models) {
  evidence.phase = 'documents'
  await page.getByTestId('nav-documents').click()
  const documents = page.getByTestId('documents-view')
  await documents.waitFor({ state: 'visible' })
  const [historyResponse] = await Promise.all([
    page.waitForResponse(apiResponse(origin, 'GET', '/api/documents/quickstart/history')),
    documents.locator('[data-document-id="quickstart"]').click(),
  ])
  check(historyResponse.ok(), 'document_history_http_failure')
  const history = page.getByTestId('document-history')
  await history.waitFor({ state: 'visible' })
  const { versions } = await historyResponse.json()
  check(versions.some((item) => item.version === activeVersion && item.active), 'document_version_missing')
  await history.getByText(activeVersion, { exact: true }).waitFor({ state: 'visible' })
  const { chunks } = await readLoopbackJson(page, origin, '/api/documents/quickstart/chunks')
  check(chunks.length > 0, 'quickstart_chunks_missing')
  const first = page.getByTestId('document-chunks').locator('details').first()
  await first.locator('summary').click()
  check(await first.locator('pre').textContent() === chunks[0].text, 'quickstart_chunk_text_mismatch')
  evidence.documents = { document_id: 'quickstart', history_count: versions.length, visible_version: activeVersion,
    chunk_count: chunks.length, first_chunk_text_verified: true }
  await capture(page, output, 'documents.png')

  evidence.phase = 'settings'
  await page.getByTestId('nav-settings').click()
  const settings = page.getByTestId('settings-view')
  await settings.waitFor({ state: 'visible' })
  const answerModel = await settings.getByTestId('answer-model').inputValue()
  const embeddingModel = await settings.getByTestId('embedding-model').inputValue()
  check(answerModel === models.answer_model && embeddingModel === models.embedding_model, 'displayed_settings_models_mismatch')
  check(answerModel && embeddingModel && answerModel !== embeddingModel, 'independent_models_missing')
  check(await settings.locator('input[type="password"]').count() === 0, 'credential_control_in_settings')
  evidence.settings = { answer_model: answerModel, embedding_model: embeddingModel }
  await capture(page, output, 'settings.png')
  await page.getByTestId('nav-chat').click()
  await page.getByTestId('question-input').waitFor({ state: 'visible' })
}

async function readLoopbackJson(page, origin, path) {
  const response = await page.request.get(new URL(path, origin).href, { maxRedirects: 0 })
  check(response.ok(), 'fixture_read_http_failure')
  const result = await response.json()
  checkPublic(JSON.stringify(result))
  return result
}

async function runUiJob(page, origin, view, submit, method, path, expectedBody, kind, evidence) {
  const [response] = await Promise.all([
    page.waitForResponse(apiResponse(origin, method, path)),
    submit.click(),
  ])
  check(response.status() === 202, `${kind}_not_accepted`)
  const sent = response.request().postDataJSON()
  check(Object.keys(sent).length === Object.keys(expectedBody).length
    && Object.entries(expectedBody).every(([key, value]) => sent[key] === value), `${kind}_request_mismatch`)
  const { job: queued } = await response.json()
  check(/^[a-f0-9]{32}$/.test(queued?.id) && queued.kind === kind
    && ['queued', 'running', 'succeeded'].includes(queued.state), `${kind}_job_missing`)
  evidence[kind] = { job_id: queued.id, accepted_state: queued.state }
  const jobNotice = view.locator(`[data-testid="index-job"][data-job-id="${queued.id}"]`)
  await jobNotice.and(view.locator('[data-status="succeeded"], [data-status="failed"]')).waitFor({ state: 'visible', timeout: 120_000 })
  const { job } = await readLoopbackJson(page, origin, `/api/jobs/${queued.id}`)
  evidence[kind].displayed_state = await jobNotice.getAttribute('data-status')
  check(evidence[kind].displayed_state === 'succeeded' && job.state === 'succeeded', `${kind}_job_failed`)
  return job.result
}

function indexResult(index, model, dimensions) {
  check(index?.embedding_model === model && index.embedding_dimension === dimensions, 'job_index_model_or_dimensions_mismatch')
  check(index.index_status === 'ready' && index.document_count === 1 && index.chunk_count === 5, 'job_index_coverage_mismatch')
  check(/^[a-f0-9]{32}$/.test(index.generation_id) && index.vector_generation_id === index.generation_id
    && index.bm25_generation_id === index.generation_id, 'job_index_generations_mixed')
  return {
    model, dimensions, generation: index.generation_id, snapshot: index.snapshot_id,
    document_count: index.document_count, chunk_count: index.chunk_count,
  }
}

async function verifyMutations(page, origin, output, evidence) {
  evidence.phase = 'fixture_preflight'
  const [status, { documents: initial }, { bundles }] = await Promise.all([
    readLoopbackJson(page, origin, '/api/status'),
    readLoopbackJson(page, origin, '/api/documents'),
    readLoopbackJson(page, origin, '/api/bundles'),
  ])
  check(initial.length === 0 && status.corpus.document_count === 0 && status.corpus.chunk_count === 0
    && status.corpus.vector_generation_id == null && status.corpus.bm25_generation_id == null
    && status.settings.embedding_model === originalEmbedding && status.job === null
    && bundles.length === 2 && bundles.includes(initialBundle) && bundles.includes(mutationBundle), 'expected_empty_isolated_fixture')
  evidence.fixture = { initial_documents: 0, allowed_bundles: [initialBundle, mutationBundle] }

  evidence.phase = 'import_current_version'
  await page.getByTestId('nav-documents').click()
  const documents = page.getByTestId('documents-view')
  const bundle = documents.getByTestId('bundle-selector')
  await bundle.selectOption(initialBundle)
  const imported = await runUiJob(page, origin, documents, documents.getByTestId('import-bundle'), 'POST', '/api/corpus', {
    action: 'import', bundle_id: initialBundle,
  }, 'import', evidence)
  evidence.import.index = indexResult(imported.index, originalEmbedding, 1536)
  const remote = documents.getByTestId('document-item').filter({ hasText: 'Remote Config' })
  await remote.getByText(`${initialVersion} · 5 фрагм.`, { exact: true }).waitFor({ state: 'visible' })
  await remote.click()
  const history = documents.getByTestId('document-history')
  await history.getByText(initialVersion, { exact: true }).waitFor({ state: 'visible' })
  const { chunks: beforeChunks } = await readLoopbackJson(page, origin, `/api/documents/${mutationDocument}/chunks`)
  check(beforeChunks.length === 5 && beforeChunks.every((chunk) => chunk.version === initialVersion), 'imported_version_chunks_missing')
  evidence.import.active_chunk_ids = beforeChunks.map((chunk) => chunk.chunk_id)

  evidence.phase = 'replace_document'
  await bundle.selectOption(mutationBundle)
  const replaced = await runUiJob(page, origin, documents, documents.getByTestId('replace-document'), 'POST', '/api/corpus', {
    action: 'replace', document_id: mutationDocument, bundle_id: mutationBundle,
  }, 'replace', evidence)
  evidence.replace.index = indexResult(replaced.index, originalEmbedding, 1536)
  check(evidence.replace.index.generation !== evidence.import.index.generation
    && evidence.replace.index.snapshot !== evidence.import.index.snapshot, 'replacement_generation_unchanged')
  await remote.getByText(`${mutationVersion} · 5 фрагм.`, { exact: true }).waitFor({ state: 'visible' })
  await history.getByRole('listitem').filter({ hasText: mutationVersion }).getByText(/^Активная/).waitFor({ state: 'visible' })
  await history.getByRole('listitem').filter({ hasText: initialVersion }).getByText(/^Архивная/).waitFor({ state: 'visible' })
  const { chunks: afterChunks } = await readLoopbackJson(page, origin, `/api/documents/${mutationDocument}/chunks`)
  const oldIds = new Set(evidence.import.active_chunk_ids)
  check(afterChunks.length === 5 && afterChunks.every((chunk) => chunk.version === mutationVersion && !oldIds.has(chunk.chunk_id)), 'previous_chunks_remain_active')
  evidence.replace.active_chunk_ids = afterChunks.map((chunk) => chunk.chunk_id)
  await capture(page, output, 'documents-replaced.png')

  evidence.phase = 'change_embedding_model'
  await page.getByTestId('nav-settings').click()
  const settings = page.getByTestId('settings-view')
  const answerModel = await settings.getByTestId('answer-model').inputValue()
  const embeddingModel = settings.getByTestId('embedding-model')
  check(await embeddingModel.inputValue() === originalEmbedding && answerModel === status.settings.answer_model, 'fixture_settings_mismatch')
  await embeddingModel.selectOption(replacementEmbedding)
  const changed = await runUiJob(page, origin, settings, settings.getByTestId('save-settings'), 'PUT', '/api/settings', {
    answer_model: answerModel, embedding_model: replacementEmbedding,
  }, 'settings', evidence)
  evidence.settings.index = indexResult(changed.index, replacementEmbedding, 3072)
  check(evidence.settings.index.generation !== evidence.replace.index.generation
    && evidence.settings.index.snapshot === evidence.replace.index.snapshot, 'model_switch_generation_mismatch')
  check(changed.settings.answer_model === answerModel && changed.settings.embedding_model === replacementEmbedding
    && await settings.getByTestId('answer-model').inputValue() === answerModel
    && await embeddingModel.inputValue() === replacementEmbedding, 'model_switch_changed_wrong_setting')
  evidence.settings.answer_model = answerModel
  await capture(page, output, 'settings-reindexed.png')

  await page.getByTestId('nav-chat').click()
  const question = 'In Remote Config, how often does Hermes poll for changes after startup?'
  const result = await askThroughUi(page, origin, question, evidence)
  evidence.phase = 'query_reindexed_corpus'
  check(/\b(?:5|five)[ -]+minutes?\b/i.test(result.answer), 'replacement_answer_missing_poll_interval')
  const { vector, bm25, final_context: finalContext, verification, snapshot } = result.diagnostics
  check(vector.state === 'ok' && bm25.state === 'ok' && verification.state === 'ok', 'replacement_diagnostic_failed')
  check(snapshot.generation_id === evidence.settings.index.generation && snapshot.embedding_dimension === 3072
    && result.diagnostics.embedding_model === replacementEmbedding, 'query_used_wrong_generation')
  const activeIds = new Set(evidence.replace.active_chunk_ids)
  for (const hits of [vector.hits, bm25.hits, finalContext, result.sources]) {
    check(hits.length > 0 && hits.every((hit) => hit.document_id === mutationDocument
      && hit.version === mutationVersion && activeIds.has(hit.chunk_id)), 'query_exposes_outdated_chunk')
  }
  const vectorDisplay = await retrievalPanel(page, 'tab-vector', 'vector-results', vector.hits, { status: 'vector-status' })
  const bm25Display = await retrievalPanel(page, 'tab-bm25', 'bm25-results', bm25.hits, { status: 'bm25-status' })
  const contextDisplay = await retrievalPanel(page, 'tab-context', 'final-context', finalContext, { exactText: true })
  const visibleSources = page.getByTestId('chat-result').first().getByTestId('sources').getByTestId('source-link')
  check(await visibleSources.count() === result.sources.length, 'replacement_source_count_mismatch')
  evidence.diagnostics = { vector: vectorDisplay, bm25: bm25Display, context: contextDisplay, generation: snapshot.generation_id, dimensions: snapshot.embedding_dimension }
  evidence.sources = result.sources
  await capture(page, output, 'chat-reindexed.png')
}

function observedSources(expected, result) {
  const { vector, bm25, final_context: context } = result.diagnostics
  return expected.map((source) => ({
    ...source,
    vector_rank: vector.hits.find((hit) => sameSource(hit, source))?.rank ?? null,
    bm25_rank: bm25.hits.find((hit) => sameSource(hit, source))?.rank ?? null,
    context_rank: context.find((hit) => sameSource(hit, source))?.rank ?? null,
    cited: result.sources.some((citation) => sameSource(citation, source)),
  }))
}

function assertSupportedQuotes(result) {
  const context = new Map(result.diagnostics.final_context.map((hit) => [hit.chunk_id, hit]))
  check(context.size === result.diagnostics.final_context.length, 'duplicate_final_context')
  for (const source of result.sources) {
    const chunk = context.get(source.chunk_id)
    check(chunk && sameSource(source, chunk) && source.version === chunk.version
      && source.source_locator === chunk.source_locator, 'citation_metadata_mismatch')
  }
  for (const claim of result.claims) {
    check(claim.text && claim.evidence.length > 0, 'claim_lacks_evidence')
    for (const citation of claim.evidence) {
      check(citation.block > 0 && citation.quotation && context.get(citation.chunk_id)?.text.includes(citation.quotation), 'citation_quote_missing_from_context')
    }
  }
}

async function verifyHomeworkCase(page, origin, screenshots, screenshotPrefix, id, row, mapSearch) {
  const started = performance.now()
  const expectedStatus = row.answerability === 'answerable' ? 'answered' : 'insufficient'
  const result = await askThroughUi(page, origin, row.question, row.browser, expectedStatus, (actual) => {
    row.result = actual
    row.elapsed_seconds = Math.round(performance.now() - started) / 1_000
  }, mapSearch)
  const chat = page.getByTestId('chat-result').first()
  const questionHeading = await chat.getByRole('heading', { level: 2 }).innerText()
  check(cleanText(questionHeading) === cleanText(row.question), 'displayed_question_mismatch')
  row.dom_checks.question_answer_status = true

  await assertSourceLinks(page, result)
  assertSupportedQuotes(result)
  row.dom_checks.source_links_versions_and_exact_quotes = true
  if (expectedStatus === 'insufficient') {
    check(result.claims.length === 0 && result.sources.length === 0 && /нет достаточного подтверждения/i.test(result.answer), 'unknown_refusal_mismatch')
    row.dom_checks.explicit_refusal_without_sources = true
  } else {
    check(result.claims.length > 0 && result.sources.length > 0, 'answered_without_evidence')
  }

  const { vector, bm25, final_context: context, verification, api_usage: usage } = result.diagnostics
  const diagnostics = page.getByTestId('diagnostics')
  check(cleanText(await diagnostics.getByTestId('diagnostics-question').innerText()).includes(row.question), 'diagnostics_question_mismatch')
  check((await diagnostics.innerText()).includes(result.request_id), 'diagnostics_request_id_mismatch')
  check(vector.state === 'ok' && bm25.state === 'ok', 'retrieval_channel_failure')
  await retrievalPanel(page, 'tab-vector', 'vector-results', vector.hits, { status: 'vector-status' })
  await retrievalPanel(page, 'tab-bm25', 'bm25-results', bm25.hits, { status: 'bm25-status' })
  await retrievalPanel(page, 'tab-context', 'final-context', context, { exactText: true })
  row.dom_checks.retrieval = { vector_rows: vector.hits.length, bm25_rows: bm25.hits.length, exact_context_rows: context.length }

  check(verification.state === 'ok' && verification.verdict === expectedStatus
    && verification.final_claims === result.claims.length && Array.isArray(verification.decisions), 'semantic_verification_mismatch')
  await page.getByTestId('tab-verification').click()
  await visibleStatus(diagnostics, 'verification-status', 'ok')
  const decisions = diagnostics.getByTestId('verification-results').getByTestId('verification-row')
  check(await decisions.count() === verification.decisions.length, 'verification_row_count')
  for (const [index, decision] of verification.decisions.entries()) {
    const visible = decisions.nth(index)
    check(await visible.isVisible() && await visible.getAttribute('data-action') === decision.action, 'verification_decision_mismatch')
  }
  row.dom_checks.verification = { state: verification.state, verdict: verification.verdict, decisions: verification.decisions.length }
  row.expected_source_observations = observedSources(row.expected_sources, result)

  await capture(page, screenshots, `${id}-answer.png`)
  await page.getByTestId('tab-context').click()
  await capture(page, screenshots, `${id}-diagnostics.png`)
  row.screenshots = [`${screenshotPrefix}/${id}-answer.png`, `${screenshotPrefix}/${id}-diagnostics.png`]
  check(row.expected_source_observations.every((source) => source.context_rank !== null), 'expected_context_missing')
  check(usage?.embedding_calls > 0 && usage.answer_calls > 0 && usage.verification_calls > 0
    && usage.by_model?.[verification.model]?.verification_calls > 0, 'live_usage_missing')
}

function sameIds(observed, expected) {
  const expectedIds = new Set(expected)
  return observed.length === expected.length && new Set(observed).size === observed.length
    && observed.every((id) => expectedIds.has(id))
}

async function verifyGraphMetadata(page, origin, graph, result) {
  const snapshot = result.diagnostics.snapshot
  check(graph.snapshot_id === snapshot.snapshot_id && graph.generation_id === snapshot.vector_generation_id
    && graph.generation_id === snapshot.bm25_generation_id && !graph.corpus_update_pending, 'graph_generation_does_not_match_live_query')
  const { documents } = await readLoopbackJson(page, origin, '/api/documents')
  const chunkLists = await Promise.all(documents.map(({ document_id }) => (
    readLoopbackJson(page, origin, `/api/documents/${encodeURIComponent(document_id)}/chunks`)
  )))
  const chunks = chunkLists.flatMap((listing) => listing.chunks)
  const sectionCount = documents.reduce((total, item) => total + item.section_tree.length, 0)
  const expectedCounts = {
    documents: documents.length, sections: sectionCount, chunks: chunks.length,
    duplicates: chunks.filter((chunk) => chunk.duplicate_of).length,
  }
  check(documents.length === 12 && chunks.length === 221 && sectionCount > 0, 'unexpected_active_corpus')
  check(Object.entries(expectedCounts).every(([name, count]) => graph.counts[name] === count), 'graph_metadata_counts_mismatch')
  check(graph.coverage === null, 'graph_coverage_not_supported_by_corpus')

  const nodes = new Map(graph.nodes.map((node) => [node.id, node]))
  check(nodes.size === graph.nodes.length, 'graph_node_ids_not_unique')
  const documentNodes = graph.nodes.filter((node) => node.kind === 'document')
  const sectionNodes = graph.nodes.filter((node) => node.kind === 'section')
  const chunkNodes = graph.nodes.filter((node) => node.kind === 'chunk')
  check(documentNodes.length + sectionNodes.length + chunkNodes.length === nodes.size, 'unexpected_graph_node_kind')
  check(sameIds(documentNodes.map((node) => node.document_id), documents.map((item) => item.document_id))
    && sameIds(chunkNodes.map((node) => node.id), chunks.map((item) => item.chunk_id)), 'graph_node_inventory_mismatch')
  check(sameIds(sectionNodes.map((node) => JSON.stringify([node.document_id, node.section_path])),
    documents.flatMap((item) => item.section_tree.map((section) => JSON.stringify([item.document_id, section.section_path])))), 'graph_heading_inventory_mismatch')
  for (const node of documentNodes) {
    const metadata = documents.find((item) => item.document_id === node.document_id)
    check(node.version === metadata.version && node.source_locator === metadata.source_uri, 'graph_document_source_mismatch')
  }
  for (const node of sectionNodes) {
    const metadata = documents.find((item) => item.document_id === node.document_id)
    const section = metadata.section_tree.find((item) => JSON.stringify(item.section_path) === JSON.stringify(node.section_path))
    const expectedLocator = section.heading_line == null ? chunks.find((item) => item.document_id === node.document_id).source_locator
      : `${metadata.source_uri}#L${section.heading_line}`
    check(node.version === metadata.version && node.source_locator === expectedLocator, 'graph_section_source_mismatch')
  }
  for (const chunk of chunks) {
    const node = nodes.get(chunk.chunk_id)
    check(sameSource({ ...node, chunk_id: node.id }, chunk) && node.version === chunk.version
      && node.source_locator === chunk.source_locator, 'graph_chunk_source_mismatch')
  }

  const memberships = []
  const duplicates = []
  for (const edge of graph.edges) {
    const source = nodes.get(edge.source)
    const target = nodes.get(edge.target)
    check(source && target && source.id !== target.id, 'graph_edge_endpoints_invalid')
    if (edge.kind === 'duplicate') {
      check(source.kind === 'chunk' && target.kind === 'chunk', 'unexpected_duplicate_edge_type')
      duplicates.push(JSON.stringify([source.id, target.id]))
    } else {
      check(edge.kind === 'contains' && source.kind !== 'chunk' && target.kind !== 'document'
        && source.document_id === target.document_id && source.version === target.version, 'unexpected_membership_edge_type')
      if (source.kind === 'section') {
        const parentPath = target.section_path.slice(0, source.section_path.length)
        check(JSON.stringify(parentPath) === JSON.stringify(source.section_path)
          && (target.kind === 'chunk' ? target.section_path.length === source.section_path.length
            : target.section_path.length > source.section_path.length), 'graph_parent_section_mismatch')
      }
      memberships.push(target.id)
    }
  }
  check(sameIds(memberships, [...sectionNodes, ...chunkNodes].map((node) => node.id)), 'graph_membership_count_or_target_mismatch')
  check(sameIds(duplicates, chunks.filter((chunk) => chunk.duplicate_of).map((chunk) => JSON.stringify([chunk.chunk_id, chunk.duplicate_of]))), 'graph_exact_duplicate_edges_mismatch')
  return { nodes, counts: expectedCounts, membership_edges: memberships.length, duplicate_edges: duplicates.length }
}

async function displayedGraphNodes(map, expected, canvas) {
  await map.locator(`[data-testid="graph-canvas"][data-node-count="${expected.length}"]`).waitFor({ state: 'visible' })
  const rows = await map.getByTestId('graph-node-select').evaluateAll((buttons) => buttons.map((button) => ({
    id: button.getAttribute('data-node-id'), retrieved: button.getAttribute('data-retrieved'), context: button.getAttribute('data-context'),
  })))
  check(sameIds(rows.map((node) => node.id), expected.map((node) => node.id)), 'graph_visible_node_ids_mismatch')
  check(Number(await canvas.getAttribute('data-node-count')) === rows.length, 'graph_drawn_node_count_mismatch')
  return rows
}

async function graphPageHeight(page) {
  return page.getByTestId('knowledge-map').evaluate((map) => {
    const contentHeight = Math.ceil(map.getBoundingClientRect().bottom + window.scrollY)
    return { content: contentHeight, page: document.documentElement.scrollHeight }
  })
}

async function verifyGraph(page, origin, output, result, evidence) {
  evidence.phase = 'graph_fetch'
  const [response] = await Promise.all([
    page.waitForResponse(apiResponse(origin, 'GET', '/api/graph')),
    page.getByTestId('nav-map').click(),
  ])
  check(response.ok(), 'graph_http_failure')
  const graph = await response.json()
  checkPublic(JSON.stringify(graph))
  const metadata = await verifyGraphMetadata(page, origin, graph, result)
  evidence.graph = { snapshot_id: graph.snapshot_id, generation_id: graph.generation_id, counts: metadata.counts,
    membership_edges: metadata.membership_edges, duplicate_edges: metadata.duplicate_edges, source: '/api/graph' }

  evidence.phase = 'graph_render'
  const map = page.getByTestId('knowledge-map')
  const viewport = map.getByTestId('graph-viewport')
  await viewport.waitFor({ state: 'visible' })
  const canvas = viewport.locator('canvas[data-testid="graph-canvas"][data-ready="true"]')
  await canvas.waitFor({ state: 'visible' })
  const webgl = await canvas.evaluate((element) => {
    const gl = element.getContext('webgl2')
    return gl && !gl.isContextLost() && element.width > 0 && element.height > 0 ? gl.getParameter(gl.VERSION) : null
  })
  check(webgl?.startsWith('WebGL 2.0'), 'graph_webgl_not_active')
  evidence.graph.render = { webgl, canvas_nodes: graph.nodes.length }
  const rows = await displayedGraphNodes(map, graph.nodes, canvas)
  for (const [name, count] of Object.entries(metadata.counts)) {
    const stat = map.locator(`[data-graph-metric="${name}"]`)
    await stat.waitFor({ state: 'visible' })
    check((await stat.innerText()).split(/\D+/).includes(String(count)), 'graph_displayed_count_mismatch')
  }
  check(/не оценено/i.test(await map.locator('[data-graph-metric="coverage"]').innerText()), 'graph_coverage_label_missing')
  const legend = map.getByTestId('graph-legend')
  for (const kind of ['contains', 'duplicate', 'retrieved', 'context']) {
    await legend.locator(`[data-legend-kind="${kind}"]`).waitFor({ state: 'visible' })
  }

  evidence.phase = 'graph_live_highlights'
  const context = new Set(result.diagnostics.final_context.map((item) => item.chunk_id))
  const retrieved = new Set([...result.diagnostics.vector.hits, ...result.diagnostics.bm25.hits].map((item) => item.chunk_id))
  check(context.size > 0 && retrieved.size >= context.size && [...retrieved, ...context].every((id) => metadata.nodes.get(id)?.kind === 'chunk'), 'graph_live_hits_missing_from_metadata')
  const highlight = map.locator('[data-testid="graph-highlight"][data-mode="matched"]')
  await highlight.waitFor({ state: 'visible' })
  check(Number(await highlight.getAttribute('data-retrieved-count')) === retrieved.size
    && Number(await highlight.getAttribute('data-context-count')) === context.size, 'graph_highlight_count_mismatch')
  check(sameIds(rows.filter((row) => row.retrieved === 'true').map((row) => row.id), [...retrieved])
    && sameIds(rows.filter((row) => row.context === 'true').map((row) => row.id), [...context]), 'graph_highlighted_ids_mismatch')
  evidence.graph.highlights = { request_id: result.request_id, retrieved: [...retrieved], final_context: [...context] }

  evidence.phase = 'graph_filter_and_selection'
  const selectedNode = metadata.nodes.get(result.sources[0].chunk_id)
  check(selectedNode && graph.areas.some((area) => area.id === selectedNode.area), 'graph_selection_area_missing')
  const filter = map.getByTestId('graph-filter')
  await filter.selectOption(selectedNode.area)
  const filtered = graph.nodes.filter((node) => node.area === selectedNode.area)
  check(filtered.length > 0 && filtered.length < rows.length, 'graph_filter_not_narrowing')
  await displayedGraphNodes(map, filtered, canvas)
  const selection = map.getByTestId('graph-node-select').and(map.locator(`[data-node-id="${selectedNode.id}"]`))
  await selection.click()
  await selection.and(map.locator('[aria-pressed="true"]')).waitFor({ state: 'visible' })
  await canvas.and(viewport.locator(`[data-selected-id="${selectedNode.id}"]`)).waitFor({ state: 'visible' })
  const source = map.getByTestId('graph-node-source')
  check(await source.isVisible() && await source.getAttribute('href') === selectedNode.source_locator, 'graph_selected_source_mismatch')
  check((await map.getByTestId('graph-node-version').innerText()).includes(selectedNode.version), 'graph_selected_version_mismatch')
  evidence.graph.filter = { area: selectedNode.area, all_nodes: rows.length, filtered_nodes: filtered.length }
  evidence.graph.selection = { node_id: selectedNode.id, source_locator: selectedNode.source_locator, version: selectedNode.version }

  evidence.phase = 'graph_camera_controls'
  await filter.selectOption('all')
  await displayedGraphNodes(map, graph.nodes, canvas)
  await map.getByTestId('graph-reset').click()
  const initialDistance = Number(await canvas.getAttribute('data-distance'))
  check(initialDistance > 0 && Number(await canvas.getAttribute('data-zoom')) === 1, 'graph_camera_initial_state_invalid')
  const waitForDistance = (comparison) => page.waitForFunction(({ comparison, initialDistance }) => {
    const node = document.querySelector('[data-testid="graph-canvas"]')
    const distance = Number(node?.getAttribute('data-distance'))
    return distance > 0 && (comparison === 'nearer' ? distance < initialDistance : comparison === 'farther' ? distance > initialDistance : Math.abs(distance - initialDistance) < 0.01)
  }, { comparison, initialDistance })
  await map.getByTestId('graph-zoom-in').click()
  await waitForDistance('nearer')
  const nearer = Number(await canvas.getAttribute('data-distance'))
  await map.getByTestId('graph-reset').click()
  await waitForDistance('reset')
  await map.getByTestId('graph-zoom-out').click()
  await waitForDistance('farther')
  const farther = Number(await canvas.getAttribute('data-distance'))
  await map.getByTestId('graph-reset').click()
  await waitForDistance('reset')
  check(Number(await canvas.getAttribute('data-zoom')) === 1, 'graph_zoom_reset_mismatch')
  const azimuth = Number(await canvas.getAttribute('data-azimuth'))
  const canvasBox = await canvas.boundingBox()
  check(canvasBox && Number.isFinite(azimuth), 'graph_orbit_surface_missing')
  await page.mouse.move(canvasBox.x + canvasBox.width / 2, canvasBox.y + canvasBox.height / 2)
  await page.mouse.down()
  await page.mouse.move(canvasBox.x + canvasBox.width / 2 + 90, canvasBox.y + canvasBox.height / 2 + 24, { steps: 8 })
  await page.mouse.up()
  await page.waitForFunction((startingAngle) => Math.abs(Number(document.querySelector('[data-testid="graph-canvas"]')?.dataset.azimuth) - startingAngle) > 0.03, azimuth)
  const draggedAzimuth = Number(await canvas.getAttribute('data-azimuth'))
  await map.getByTestId('graph-reset').click()
  const reducedMotion = map.getByTestId('graph-reduced-motion')
  const initialMotion = await reducedMotion.isChecked()
  await reducedMotion.setChecked(!initialMotion)
  await canvas.and(viewport.locator(`[data-reduced-motion="${!initialMotion}"]`)).waitFor({ state: 'visible' })
  await reducedMotion.setChecked(initialMotion)
  await canvas.and(viewport.locator(`[data-reduced-motion="${initialMotion}"]`)).waitFor({ state: 'visible' })
  evidence.graph.controls = { initial_distance: initialDistance, zoom_in_distance: nearer, zoom_out_distance: farther,
    reset_distance: Number(await canvas.getAttribute('data-distance')), motion_toggle_verified: true,
    before_drag_azimuth: azimuth, after_drag_azimuth: draggedAzimuth }

  evidence.phase = 'graph_pointer_selection'
  await canvas.scrollIntoViewIfNeeded()
  const pickBox = await canvas.boundingBox()
  const target = await viewport.locator('.kc-map-world-label[data-node-id^="document:"]:visible').first().evaluate((label) => ({
    id: label.dataset.nodeId, x: Number(label.dataset.sceneX), y: Number(label.dataset.sceneY),
  }))
  check(pickBox && target.id && target.x > 0 && target.y > 0, 'graph_pointer_target_missing')
  await page.mouse.click(pickBox.x + target.x, pickBox.y + target.y)
  await canvas.and(viewport.locator(`[data-selected-id="${target.id}"]`)).waitFor({ state: 'visible' })
  evidence.graph.controls.pointer_selected_id = target.id

  evidence.phase = 'graph_viewports'
  await selection.click()
  const desktopHeight = await graphPageHeight(page)
  check(desktopHeight.page <= desktopHeight.content + 3, 'graph_desktop_vertical_overflow')
  await capture(page, output, 'map.png')
  const desktopCanvasWidth = await canvas.evaluate((element) => element.clientWidth)
  await page.setViewportSize({ width: 390, height: 844 })
  try {
    await canvas.waitFor({ state: 'visible' })
    await page.waitForFunction((desktopWidth) => {
      const element = document.querySelector('[data-testid="graph-canvas"]')
      return element && element.clientWidth > 0 && element.clientWidth < desktopWidth && element.width > 0
    }, desktopCanvasWidth)
    const fits = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 2)
    check(fits, 'graph_narrow_viewport_horizontal_overflow')
    const narrowHeight = await graphPageHeight(page)
    check(narrowHeight.page <= narrowHeight.content + 3, 'graph_narrow_vertical_overflow')
    evidence.graph.viewport_heights = { desktop: desktopHeight, narrow: narrowHeight }
    await capture(page, output, 'map-narrow.png')
  } finally {
    await page.setViewportSize({ width: 1440, height: 1000 })
  }
  evidence.graph.screenshots = graphScreens

  evidence.phase = 'graph_document_history'
  await map.getByTestId('graph-node-history').click()
  const history = page.getByTestId('document-history')
  await history.getByText(selectedNode.version, { exact: true }).waitFor({ state: 'visible' })
  const documentButton = page.locator(`[data-document-id="${selectedNode.document_id}"][aria-pressed="true"]`)
  check(await documentButton.isVisible(), 'graph_history_document_mismatch')
  evidence.graph.document_history = { document_id: selectedNode.document_id, selected_version: selectedNode.version }

  evidence.phase = 'graph_return_to_chat'
  await page.getByTestId('nav-chat').click()
  const chat = page.getByTestId('chat-result').first()
  await visibleStatus(chat, 'query-status', result.status)
  check(cleanText(await chat.getByTestId('answer-text').innerText()) === cleanText(result.answer)
    && (await page.getByTestId('diagnostics').innerText()).includes(result.request_id), 'live_chat_result_lost_after_map')
  evidence.graph.chat_result_retained = true
  evidence.graph.verdict = 'PASS'
}

async function verifyHomework(page, base, output, screenshotDirectory, screenshotPrefix, evidence, mapScenario) {
  const cases = await readBaseline()
  check(cases.length === baselineIds.length && cases.every((item, index) => item.question_id === `RAG-01-${baselineIds[index]}`), 'homework_baseline_changed')
  checkPublic(JSON.stringify(cases))
  const rows = await open(join(output, 'browser.jsonl'), 'wx')
  const counts = { recorded: 0, answered: 0, insufficient: 0, structural_pass: 0, structural_fail: 0 }
  const failures = []
  evidence.homework = { expected: baselineIds.length, counts, failures, fact_review: 'pending' }
  try {
    for (const [index, item] of cases.entries()) {
      const id = baselineIds[index]
      evidence.phase = id
      const started = performance.now()
      const row = { ...item, result: null, browser: {}, dom_checks: {}, fact_review: 'pending' }
      let halt = false
      try {
        if (index > 0) {
          const reload = await page.reload()
          check(reload?.ok() && new URL(page.url()).origin === base.origin, 'local_page_load_failed')
        }
        if (new URL(page.url()).searchParams.get('view') === 'map') await page.getByTestId('nav-chat').click()
        const mapSearch = mapScenario && index === 1 && evidence.graph?.verdict === 'PASS'
        await verifyHomeworkCase(page, base.origin, screenshotDirectory, screenshotPrefix, id, row, mapSearch)
        if (mapSearch) evidence.graph.map_query = { question_id: item.question_id, ...row.browser.map }
        row.verdict = 'PASS'
        counts.structural_pass += 1
      } catch (error) {
        row.verdict = 'FAIL'
        row.error = error instanceof AcceptanceError ? error.message : 'browser_case_execution_failed'
        failures.push({ question_id: row.question_id, error: row.error })
        counts.structural_fail += 1
        halt = !row.result || row.browser.http_status !== 200 || row.error === 'live_usage_missing'
      }
      counts.recorded += 1
      if (row.result?.status === 'answered') counts.answered += 1
      if (row.result?.status === 'insufficient') counts.insufficient += 1
      row.case_seconds = Math.round(performance.now() - started) / 1_000
      const serialized = JSON.stringify(row)
      checkPublic(serialized)
      await rows.writeFile(`${serialized}\n`)
      await rows.sync()
      console.log(`${item.question_id} ${row.verdict}`)
      if (halt) throw new AcceptanceError(row.error)
      if (index === 0 && row.verdict === 'PASS' && mapScenario) {
        try {
          await verifyGraph(page, base.origin, output, row.result, evidence)
          console.log('RAG-08-EDU graph browser checks PASS')
        } catch (error) {
          evidence.graph ??= {}
          evidence.graph.verdict = 'FAIL'
          evidence.graph.failed_phase = evidence.phase
          evidence.graph.error = error instanceof AcceptanceError ? error.message : `${evidence.phase}_execution_failed`
          console.error(`RAG-08-EDU graph browser checks FAIL (${evidence.graph.error})`)
        }
      }
    }
  } finally {
    await rows.close()
  }
  check(counts.recorded === 10 && counts.answered === 9 && counts.insufficient === 1 && counts.structural_pass === 10, 'homework_browser_criteria_failed')
  check(!mapScenario || evidence.graph?.verdict === 'PASS', 'graph_browser_criteria_failed')
}

async function main() {
  const options = readOptions()
  const mapReplay = options.stage === 'rag08-visual'
  const mapScenario = options.stage === 'rag08' || mapReplay
  const homework = options.stage === 'rag05' || options.stage === 'rag08'
  const mutations = options.stage === 'rag04-mutations'
  const navigation = options.stage === 'rag04-navigation'
  const reportBase = join(root, 'reports', mapScenario ? 'RAG-08-EDU' : homework ? 'RAG-05' : 'RAG-04')
  const report = mutations ? join(reportBase, 'mutations') : navigation ? join(reportBase, 'navigation')
    : mapReplay ? join(reportBase, 'visual-check') : reportBase
  const screenshots = mutations ? mutationScreens : navigation ? navigationScreens : mapReplay ? graphScreens : acceptanceScreens
  const output = options.run ? join(report, 'runs', options.run) : report
  await mkdir(output, { recursive: true })
  const screenshotScope = mapScenario ? 'regression' : 'submission'
  const screenshotDirectory = join(output, screenshotScope, 'screenshots')
  const outputNames = homework
    ? ['browser.json', 'browser.jsonl', ...homeworkScreens.map((name) => join(screenshotScope, 'screenshots', name)), ...(mapScenario ? graphScreens : [])]
    : ['browser.json', ...screenshots]
  for (const name of outputNames) {
    check(!await exists(join(output, name)), 'evidence_exists_use_new_run_slug')
  }
  if (homework) await mkdir(screenshotDirectory, { recursive: true })

  const record = await open(join(output, 'browser.json'), 'wx')
  const evidence = { stage: options.stage, started_at: new Date().toISOString(), phase: 'launch' }
  let browser
  try {
    const executablePath = await browserPath(options.browser)
    const { chromium } = require('playwright')
    browser = await chromium.launch({
      executablePath,
      headless: true,
      args: ['--disable-background-networking', '--no-proxy-server', '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1'],
    })
    evidence.browser_version = browser.version()
    const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, serviceWorkers: 'block' })
    const origin = options.base.origin
    let sourceTarget = null
    let sourceIntercepts = 0
    await context.route('**/*', async (route) => {
      const url = new URL(route.request().url())
      if (url.origin === origin) {
        await route.continue()
      } else if (sourceTarget && url.href.split('#')[0] === sourceTarget && route.request().isNavigationRequest()) {
        sourceIntercepts += 1
        await route.fulfill({ status: 200, contentType: 'text/plain', body: 'Local source navigation check' })
      } else {
        await route.abort('blockedbyclient')
      }
    })
    const page = await context.newPage()
    page.setDefaultTimeout(12_000)
    evidence.phase = 'page_load'
    const graphRequests = []
    const rememberGraphRequest = (request) => {
      const url = new URL(request.url())
      if (url.origin === origin && /(^\/api\/graph$|^\/assets\/.*(?:knowledge-map|three).*\.js$)/i.test(url.pathname)) {
        graphRequests.push(url.pathname)
      }
    }
    if (mapScenario) page.on('request', rememberGraphRequest)
    const response = await page.goto(options.base.href)
    check(response?.ok() && new URL(page.url()).origin === origin, 'local_page_load_failed')
    if (mapScenario) {
      await page.getByTestId('question-input').waitFor({ state: 'visible' })
      page.off('request', rememberGraphRequest)
      check(graphRequests.length === 0, 'initial_chat_requested_graph')
      evidence.initial_chat_graph_requests = graphRequests.length
    }
    if (homework) {
      await verifyHomework(page, options.base, output, screenshotDirectory, `${screenshotScope}/screenshots`, evidence, mapScenario)
    } else if (mutations) {
      await verifyMutations(page, origin, output, evidence)
    } else if (navigation) {
      const [status, { documents }] = await Promise.all([
        readLoopbackJson(page, origin, '/api/status'), readLoopbackJson(page, origin, '/api/documents'),
      ])
      const document = documents.find((item) => item.document_id === 'quickstart')
      check(document && status.key_configured, 'navigation_expected_active_corpus')
      await verifyNavigation(page, origin, output, evidence, document.version, status.settings)
    } else if (mapReplay) {
      const recordedPath = 'reports/RAG-08-EDU/browser.jsonl'
      const recorded = (await readFile(join(root, recordedPath), 'utf8')).split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line))
      const pinned = await pinnedCase('RAG-01-Q01')
      const saved = recorded.find((row) => row.question_id === pinned.question_id && row.question === pinned.question)
      check(saved?.verdict === 'PASS' && saved?.result?.status === 'answered', 'accepted_live_visual_replay_source_missing')
      checkPublic(JSON.stringify(saved.result))
      evidence.visual_replay = { source: recordedPath, request_id: saved.result.request_id, live_provider_calls: 0 }
      await page.route('**/api/query', async (route) => {
        const valid = route.request().method() === 'POST' && route.request().postDataJSON().question === pinned.question
        if (!valid) return await route.abort('blockedbyclient')
        await new Promise((resolve) => setTimeout(resolve, 150))
        await route.fulfill({ json: saved.result })
      })
      const result = await askThroughUi(page, origin, pinned.question, {})
      await verifyGraph(page, origin, output, result, evidence)
    } else {
      await verifyRag04(page, origin, output, evidence, (target) => {
        sourceTarget = target.split('#')[0]
        return () => sourceIntercepts === 1
      })
    }
    evidence.phase = 'complete'
    evidence.verdict = 'PASS'
  } catch (error) {
    evidence.verdict = evidence.phase === 'launch' ? 'BLOCKED' : 'FAIL'
    evidence.error = error instanceof AcceptanceError ? error.message : `${evidence.phase}_execution_failed`
    process.exitCode = 1
    console.error(`Browser acceptance ${evidence.verdict} (${evidence.error})`)
  } finally {
    try {
      await browser?.close()
    } finally {
      try {
        const serialized = JSON.stringify(evidence, null, 2)
        checkPublic(serialized)
        await record.writeFile(`${serialized}\n`)
      } finally {
        await record.close()
      }
    }
  }
  if (evidence.verdict === 'PASS') console.log(`${options.stage} browser acceptance PASS`)
}

main().catch((error) => {
  const reason = error instanceof AcceptanceError ? error.message : 'invalid_options_or_evidence_path'
  console.error(`Browser acceptance stopped (${reason})`)
  process.exitCode = 1
})
