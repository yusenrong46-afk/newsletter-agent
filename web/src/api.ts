import { createSseParser } from './sse'
import type {
  AgentEvent,
  BriefingsResponse,
  EvalsResponse,
  FeedbackItem,
  FeedbackListResponse,
  HealthResponse,
  InventoryResponse,
  OverrideResponse,
  SearchMode,
  SearchResponse,
  StatusResponse,
  TracesResponse,
} from './types'

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) {
    let detail = `HTTP ${response.status}`
    try {
      const data = (await response.json()) as { error?: string }
      if (data.error) detail = data.error
    } catch {
      // ignore non-JSON error bodies
    }
    throw new Error(detail)
  }
  return (await response.json()) as T
}

export function getStatus(): Promise<StatusResponse> {
  return fetchJson<StatusResponse>('/api/status')
}

export function getHealth(): Promise<HealthResponse> {
  return fetchJson<HealthResponse>('/healthz')
}

export function getInventory(): Promise<InventoryResponse> {
  return fetchJson<InventoryResponse>('/api/inventory')
}

export function getBriefings(): Promise<BriefingsResponse> {
  return fetchJson<BriefingsResponse>('/api/briefings')
}

export function getTraces(limit = 50, workflow?: string): Promise<TracesResponse> {
  const qs = new URLSearchParams({ limit: String(limit) })
  if (workflow) qs.set('workflow', workflow)
  return fetchJson<TracesResponse>(`/api/traces?${qs.toString()}`)
}

export function getEvals(refresh = false): Promise<EvalsResponse> {
  return fetchJson<EvalsResponse>(refresh ? '/api/evals?refresh=1' : '/api/evals')
}

export function saveOverride(payload: {
  group_key: string
  category?: string | null
  muted?: boolean
  note?: string
  reset?: boolean
}): Promise<OverrideResponse> {
  return fetchJson<OverrideResponse>('/api/overrides', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function getFeedback(limit = 100): Promise<FeedbackListResponse> {
  return fetchJson<FeedbackListResponse>(`/api/feedback?limit=${limit}`)
}

export function submitFeedback(payload: {
  target_type: FeedbackItem['target_type']
  target_id: string
  rating: 1 | -1
  tag?: string
  context?: Record<string, unknown>
}): Promise<{ ok: boolean; item: FeedbackItem }> {
  return fetchJson<{ ok: boolean; item: FeedbackItem }>('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function searchIndex(params: {
  q: string
  mode: SearchMode
  publication?: string
  days?: number | null
  limit?: number
}): Promise<SearchResponse> {
  const qs = new URLSearchParams()
  qs.set('q', params.q)
  qs.set('mode', params.mode)
  if (params.publication) qs.set('publication', params.publication)
  if (params.days) qs.set('days', String(params.days))
  if (params.limit) qs.set('limit', String(params.limit))
  return fetchJson<SearchResponse>(`/api/search?${qs.toString()}`)
}

export function submitApproval(approvalId: string, approved: boolean): Promise<{ ok: boolean }> {
  return fetchJson<{ ok: boolean }>('/api/chat/approve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ approval_id: approvalId, approved }),
  })
}

export function resetSession(sessionId: string): Promise<{ ok: boolean }> {
  return fetchJson<{ ok: boolean }>('/api/chat/reset', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId }),
  })
}

export async function streamChat(
  message: string,
  sessionId: string,
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, session_id: sessionId }),
    signal,
  })
  if (!response.ok) {
    let detail = `HTTP ${response.status}`
    try {
      const data = (await response.json()) as { error?: string }
      if (data.error) detail = data.error
    } catch {
      // ignore
    }
    throw new Error(detail)
  }
  if (!response.body) {
    throw new Error('Streaming response body is unavailable.')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let sawTerminalEvent = false

  const parser = createSseParser((parsed) => {
    const typed = parsed as unknown as AgentEvent
    if (typed.type === 'done' || typed.type === 'error') {
      sawTerminalEvent = true
    }
    onEvent(typed)
  })

  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    parser.feed(decoder.decode(value, { stream: true }))
  }

  // Flush any buffered multi-byte UTF-8 bytes and trailing SSE block.
  const trailing = decoder.decode()
  if (trailing) parser.feed(trailing)
  parser.flush()

  if (!sawTerminalEvent && !signal?.aborted) {
    throw new Error('Connection ended before the response completed.')
  }
}
