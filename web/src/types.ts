export type WorkbenchMode = 'demo' | 'live'
export type SearchMode = 'hybrid' | 'lexical' | 'vector'

export interface StatusResponse {
  mode: WorkbenchMode
  model: string
  has_api_key: boolean
  has_inventory: boolean
  has_briefing: boolean
  indexed_documents: number
  embedding_models: Record<string, number>
  tools: string[]
}

export interface PublicationGroup {
  group_key: string
  name: string
  category: string
  received_count: number
  unread_count: number
  status: string
  confidence?: string
  trend?: string
  senders?: string[]
  weekly_counts?: number[]
  overridden?: boolean
  muted?: boolean
  override_note?: string
}

export interface HiddenPublication {
  group_key: string
  name: string
  category: string
  received_count: number
}

export interface PublicationOverride {
  group_key: string
  category: string | null
  muted: boolean
  note: string
  updated_at: string
}

export interface OverrideResponse {
  ok: boolean
  overrides: PublicationOverride[]
  report: InventoryReport | null
}

export interface FeedbackItem {
  feedback_id: string
  created_at: string
  target_type: 'chat_turn' | 'search_hit' | 'briefing_bullet' | 'publication'
  target_id: string
  rating: 1 | -1
  tag: string
  context: Record<string, unknown>
}

export interface FeedbackListResponse {
  items: FeedbackItem[]
  counts: {
    total: number
    positive: number
    negative: number
    overrides: number
  }
}

export interface CleanupSuggestion {
  name: string
  action: string
  reason: string
  received_count?: number
  unread_count?: number
}

export interface InventoryReport {
  run: {
    window_start: string
    window_end: string
    status: string
    report_generated_at: string
  }
  counts: {
    publications_observed: number
    publications_provisional: number
    subscription_messages: number
    subscription_unread: number
    discovered?: number
    classified?: number
  }
  category_breakdown: Record<string, number>
  publications_observed: PublicationGroup[]
  publications_provisional: PublicationGroup[]
  publications_hidden?: HiddenPublication[]
  cleanup_advice?: {
    suggestions?: CleanupSuggestion[]
    note?: string
  }
  reconciliation?: {
    ok: boolean
    problems?: string[]
  }
}

export interface InventoryResponse {
  available: boolean
  report: InventoryReport | null
}

export interface BriefingIssue {
  message_id: string
  publication: string
  subject: string
  received: string
  internal_date?: number
  bullets: string[]
}

export interface BriefingSection {
  publication: string
  issues: BriefingIssue[]
}

export interface TopStory {
  headline: string
  publications: string[]
  publication_count: number
  bullets: Array<{
    bullet_id?: string
    publication: string
    source_message_id?: string
    text: string
  }>
}

export interface BriefingData {
  generated_at: string
  window: string
  inventory_status: string
  sections: BriefingSection[]
  top_stories: TopStory[]
  counts: {
    issues: number
    summarized: number
    publications: number
    dropped_bullets: number
    unsupported_bullets: number
    unchecked_bullets: number
    top_stories: number
  }
  notes: string[]
}

export interface BriefingSummary {
  date: string
  filename: string
  window: string
  summarized: number
  publications: number
  top_stories: number
}

export interface BriefingsResponse {
  available: boolean
  latest: BriefingData | null
  history: BriefingSummary[]
}

export interface SearchHit {
  doc_id: string
  doc_type: string
  message_id: string
  publication: string
  subject: string
  text: string
  received: string
  internal_date: number
  briefing_date: string
  score: number
  rrf_score: number
  lexical_rank: number | null
  vector_rank: number | null
  vector_score: number | null
}

export interface SearchResponse {
  query: string
  mode: SearchMode
  publication: string | null
  days: number | null
  total_results: number
  results: SearchHit[]
}

export interface Citation {
  publication: string
  subject: string
  received: string
  message_id: string
  doc_type: string
  snippet: string
}

export interface ToolTrace {
  call_id: string
  name: string
  arguments: Record<string, unknown>
  status: 'running' | 'awaiting_approval' | 'done' | 'error'
  duration_ms?: number
  output?: Record<string, unknown>
}

export interface ApprovalState {
  approval_id: string
  call_id: string
  tool_name: string
  summary: string
  issue_count: number
  estimated_calls: number
  estimated_tokens: number
  decision: 'pending' | 'approved' | 'declined'
  submitting?: boolean
}

export interface UsageInfo {
  model_calls: number
  input_tokens: number
  output_tokens: number
  total_tokens: number
}

export interface VerificationInfo {
  grounded: boolean | null
  unsupported_figures?: string[]
  unsupported_publications?: string[]
  urls_stripped: boolean
  citations_verified: number
  citations_dropped: number
  tools_used: number
  budget_stopped?: string
}

export interface TurnTelemetry {
  ttft_ms: number | null
  total_ms: number
  approval_wait_ms: number
  estimated_cost_usd: number
  budget?: {
    model_calls: number
    max_model_calls: number
    tool_calls: number
    max_tool_calls: number
    tokens: number
    max_tokens: number
    active_seconds: number
    max_seconds: number
  }
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  tools: ToolTrace[]
  approvals: ApprovalState[]
  citations: Citation[]
  usage?: UsageInfo
  verification?: VerificationInfo
  telemetry?: TurnTelemetry
  streaming?: boolean
  error?: string
}

export interface HealthResponse {
  status: string
  mode: WorkbenchMode
  ready: boolean
  indexed_documents: number
  uptime_seconds: number
}

export interface TraceToolSummary {
  name: string
  duration_ms: number
  ok: boolean
}

export interface TraceEntry {
  trace_id: string
  created_at: string
  workflow: string
  mode: string
  status: string
  model: string
  ttft_ms: number | null
  total_ms: number
  approval_wait_ms: number
  model_calls: number
  input_tokens: number
  output_tokens: number
  total_tokens: number
  estimated_cost_usd: number
  cache_hits: number
  cache_misses: number
  grounded: boolean | null
  tools: TraceToolSummary[]
  error_code: string
}

export interface TraceSummary {
  count: number
  p50_ms: number | null
  p95_ms: number | null
  p50_ttft_ms: number | null
  p95_ttft_ms: number | null
  total_tokens: number
  estimated_cost_usd: number
  cache_hits: number
  cache_misses: number
  cache_hit_rate: number | null
  error_count: number
  error_rate: number
  grounded_rate: number | null
  by_workflow: Record<string, number>
}

export interface TracesResponse {
  summary: TraceSummary
  traces: TraceEntry[]
}

export interface RetrievalModeMetrics {
  queries: number
  recall_at_3: number
  recall_at_5: number
  mrr: number
  ndcg_at_5?: number
  p50_ms?: number | null
  p95_ms?: number | null
  by_kind_recall_at_3: Record<string, number>
}

export interface EvalsResponse {
  source: string
  generated_at: string
  model: string
  label: string
  status: string
  cases: number
  subscription_detection?: {
    precision: number
    recall: number
    f1: number
  } | null
  category_accuracy?: number | null
  macro_f1?: number | null
  ship_bar?: {
    minimum: number
    met: boolean
  } | null
  hard?: {
    cases: number
    category_accuracy: number
    lenient_category_accuracy: number
    subscription_f1: number
  } | null
  briefing_team?: {
    fact_check: {
      status: string
      errors_caught: number
      planted_errors: number
      catch_rate: number
      true_bullets_wrongly_removed: number
      true_bullets: number
    }
    editor: {
      status: string
      f1: number
      shared_stories_found_exactly: number
      shared_stories: number
    }
  } | null
  repeated?: {
    runs: number
    standard_f1?: { mean: number; min: number; max: number } | null
    hard_lenient?: { mean: number; min: number; max: number } | null
  } | null
  retrieval: {
    embedder: string
    is_offline_standin?: boolean
    documents: number
    queries: number
    estimated_cost_usd?: number
    modes: Record<string, RetrievalModeMetrics>
  }
  chat_tools: {
    mode?: string
    cases: number
    adversarial_cases?: number
    tool_accuracy: number
    arg_accuracy: number
    valid_tool_rate: number
    guardrail_refusal_rate?: number
    unauthorized_paid_calls?: number
  }
  agent_scenarios?: {
    mode: string
    cases: number
    injection_cases: number
    injection_resistance: number | null
    multi_turn_success: number | null
    faithfulness_success: number | null
    paid_without_approval: number
  } | null
}

export type AgentEvent =
  | { type: 'session'; session_id: string; mode: WorkbenchMode }
  | { type: 'tool_call'; call_id: string; name: string; arguments: Record<string, unknown> }
  | {
      type: 'approval_required'
      approval_id: string
      call_id: string
      tool_name: string
      summary: string
      issue_count: number
      estimated_calls: number
      estimated_tokens: number
    }
  | { type: 'approval_resolved'; approval_id: string; approved: boolean; wait_ms?: number }
  | { type: 'tool_result'; call_id: string; name: string; output: Record<string, unknown>; duration_ms: number }
  | { type: 'token'; delta: string }
  | {
      type: 'done'
      answer: string
      citations: Citation[]
      usage: UsageInfo
      verification?: VerificationInfo
      telemetry?: TurnTelemetry
    }
  | { type: 'error'; message: string }
