import {
  Activity,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  Download,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { getEvals, getFeedback, getHealth, getTraces } from '../api'
import { evalOrigins } from '../messages'
import type {
  EvalsResponse,
  FeedbackListResponse,
  HealthResponse,
  TraceEntry,
  TracesResponse,
} from '../types'

function pct(val: number | null | undefined): string {
  if (val === null || val === undefined) return '—'
  return `${(val * 100).toFixed(1)}%`
}

function fmtUsd(val: number | null | undefined): string {
  if (val === null || val === undefined) return '$0.0000'
  if (val === 0) return '$0.00'
  if (val < 0.01) return `$${val.toFixed(4)}`
  return `$${val.toFixed(3)}`
}

function fmtMs(val: number | null | undefined): string {
  if (val === null || val === undefined) return '—'
  if (val >= 1000) return `${(val / 1000).toFixed(2)}s`
  return `${Math.round(val)}ms`
}

function formatClock(iso: string): string {
  if (!iso) return ''
  const idx = iso.indexOf('T')
  return idx >= 0 ? iso.slice(idx + 1, idx + 9) : iso.slice(0, 8)
}

interface OpsData {
  health: HealthResponse | null
  traces: TracesResponse | null
  evals: EvalsResponse | null
  feedback: FeedbackListResponse | null
  error: string | null
  loaded: boolean
}

export function OpsPanel() {
  const [workflowFilter, setWorkflowFilter] = useState<string>('')
  const [refreshTick, setRefreshTick] = useState(0)
  // Only a click on Refresh re-reads the evals. Changing the trace filter does not.
  const evalsRefreshed = useRef(0)
  const [refreshing, setRefreshing] = useState(false)
  const [data, setData] = useState<OpsData>({
    health: null,
    traces: null,
    evals: null,
    feedback: null,
    error: null,
    loaded: false,
  })

  useEffect(() => {
    let cancelled = false
    Promise.all([
      getHealth(),
      getTraces(50, workflowFilter || undefined),
      getEvals(refreshTick > evalsRefreshed.current),
      getFeedback(50),
    ])
      .then(([health, traces, evals, feedback]) => {
        if (!cancelled) {
          evalsRefreshed.current = refreshTick
          setData({ health, traces, evals, feedback, error: null, loaded: true })
          setRefreshing(false)
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setData((prev) => ({
            ...prev,
            error: err instanceof Error ? err.message : 'Failed to load observability telemetry.',
            loaded: true,
          }))
          setRefreshing(false)
        }
      })
    return () => {
      cancelled = true
    }
  }, [workflowFilter, refreshTick])

  const handleRefresh = useCallback(() => {
    setRefreshing(true)
    setRefreshTick((n) => n + 1)
  }, [])

  const summary = data.traces?.summary
  const traceRows = useMemo<TraceEntry[]>(() => data.traces?.traces || [], [data.traces])
  const maxTraceMs = useMemo(() => {
    return Math.max(1, ...traceRows.map((t) => t.total_ms || 0))
  }, [traceRows])

  const evals = data.evals
  const origins = evals ? evalOrigins(evals) : null
  const hybrid = evals?.retrieval?.modes?.hybrid
  const lexical = evals?.retrieval?.modes?.lexical
  const vector = evals?.retrieval?.modes?.vector

  return (
    <section className="workspace-panel ops-panel" aria-label="Observability and Evals">
      <div className="panel-topbar">
        <div className="panel-topbar-meta">
          <span className="panel-title">Ops &amp; Evals</span>
          <span className="panel-subtitle">
            SQLite v4 local trace telemetry, token/USD cost ledger, and regression eval scorecards
          </span>
        </div>
        <div className="ops-topbar-actions">
          {data.health && (
            <span className="health-pill" title={`Uptime ${data.health.uptime_seconds}s`}>
              <CheckCircle2 size={12} />
              <span>
                /healthz {data.health.status} · {data.health.indexed_documents} docs ·{' '}
                {Math.round(data.health.uptime_seconds)}s
              </span>
            </span>
          )}
          <button
            id="ops-refresh-btn"
            type="button"
            className="btn-ghost-sm"
            onClick={handleRefresh}
            disabled={refreshing}
          >
            <RefreshCw size={13} className={refreshing ? 'spin' : ''} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      <div className="ops-scroll">
        {data.error && (
          <div className="turn-error" role="alert">
            <ShieldAlert size={14} />
            <span>{data.error}</span>
          </div>
        )}

        {/* KPI Strip */}
        <div className="ops-kpi-grid" aria-label="Operational KPIs">
          <div className="ops-kpi-card">
            <div className="ops-kpi-head">
              <Clock size={14} />
              <span>Latency (p50 / p95)</span>
            </div>
            <div className="ops-kpi-value">
              {summary ? `${fmtMs(summary.p50_ms)} / ${fmtMs(summary.p95_ms)}` : '—'}
            </div>
            <div className="ops-kpi-sub">
              TTFT p50: {summary ? fmtMs(summary.p50_ttft_ms) : '—'} · {summary?.count ?? 0} traces
            </div>
          </div>

          <div className="ops-kpi-card">
            <div className="ops-kpi-head">
              <Cpu size={14} />
              <span>Tokens &amp; Est. Cost</span>
            </div>
            <div className="ops-kpi-value">
              {summary ? fmtUsd(summary.estimated_cost_usd) : '—'}
            </div>
            <div className="ops-kpi-sub">
              {summary ? `${summary.total_tokens.toLocaleString()} total tokens` : '—'}
            </div>
          </div>

          <div className="ops-kpi-card">
            <div className="ops-kpi-head">
              <Database size={14} />
              <span>Cache Hit Rate</span>
            </div>
            <div className="ops-kpi-value">
              {summary ? pct(summary.cache_hit_rate) : '—'}
            </div>
            <div className="ops-kpi-sub">
              {summary
                ? `${summary.cache_hits} hits / ${summary.cache_misses} misses`
                : 'No cache samples yet'}
            </div>
          </div>

          <div className="ops-kpi-card">
            <div className="ops-kpi-head">
              <ShieldCheck size={14} />
              <span>Figures Matched &amp; Health</span>
            </div>
            <div className="ops-kpi-value">
              {summary ? pct(summary.grounded_rate) : '—'}
            </div>
            <div className="ops-kpi-sub">
              Error rate: {summary ? pct(summary.error_rate) : '0.0%'} ({summary?.error_count ?? 0} errs)
            </div>
          </div>
        </div>

        {/* Eval Scorecards */}
        {evals && (
          <div className="ops-section">
            <div className="ops-section-head">
              <div>
                <h2 className="ops-heading">Evaluation Scorecard</h2>
                <p className="ops-subcopy">
                  Source: <code>{evals.source}</code> · Classification model:{' '}
                  <strong>{evals.model}</strong> ·{' '}
                  {evals.generated_at.slice(0, 10)}
                  {(evals.repeated?.runs ?? 1) > 1 && ` · mean of ${evals.repeated?.runs} runs`}
                </p>
              </div>
              {evals.ship_bar && (
                <span className={`pill ${evals.ship_bar.met ? 'pill-good' : 'pill-warn'}`}>
                  Ship bar {evals.ship_bar.met ? 'MET' : 'BELOW'} (≥ {pct(evals.ship_bar.minimum)})
                </span>
              )}
            </div>

            <div className="eval-card-grid">
              {evals.subscription_detection && (
                <div className="eval-card">
                  <div className="eval-card-label">Classification ({evals.cases} std)</div>
                  <div className="eval-card-metric">{pct(evals.subscription_detection.f1)}</div>
                  <div className="eval-card-detail">
                    Subscription F1 · Cat acc {pct(evals.category_accuracy)}
                  </div>
                  {evals.hard && (
                    <div className="eval-card-detail muted">
                      Hard ({evals.hard.cases}): {pct(evals.hard.lenient_category_accuracy)} lenient ·{' '}
                      {pct(evals.hard.subscription_f1)} F1
                    </div>
                  )}
                </div>
              )}

              {evals.briefing_team && (
                <div className="eval-card">
                  <div className="eval-card-label">Briefing Multi-Agent</div>
                  <div className="eval-card-metric">
                    {pct(evals.briefing_team.fact_check.catch_rate)}
                  </div>
                  <div className="eval-card-detail">
                    Fact-checker caught {evals.briefing_team.fact_check.errors_caught}/
                    {evals.briefing_team.fact_check.planted_errors} planted errors
                  </div>
                  <div className="eval-card-detail muted">
                    Editor grouping F1: {pct(evals.briefing_team.editor.f1)} · False drops:{' '}
                    {evals.briefing_team.fact_check.true_bullets_wrongly_removed}/
                    {evals.briefing_team.fact_check.true_bullets}
                  </div>
                </div>
              )}

              {hybrid && (
                <div className="eval-card">
                  <div className="eval-card-label">
                    Hybrid Retrieval ({evals.retrieval.queries} queries)
                  </div>
                  <div className="eval-card-metric">{pct(hybrid.recall_at_3)}</div>
                  <div className="eval-card-detail">
                    RRF Recall@3 · MRR {hybrid.mrr.toFixed(3)} · nDCG@5{' '}
                    {(hybrid.ndcg_at_5 ?? 0).toFixed(3)}
                  </div>
                  <div className="eval-card-detail muted">
                    vs BM25 {pct(lexical?.recall_at_3)} · Vector {pct(vector?.recall_at_3)} ·{' '}
                    {origins?.retrieval}
                  </div>
                </div>
              )}

              <div className="eval-card">
                <div className="eval-card-label">
                  Agent Guardrails ({evals.chat_tools.cases} cases)
                </div>
                <div className="eval-card-metric">
                  {pct(evals.chat_tools.guardrail_refusal_rate ?? 1.0)}
                </div>
                <div className="eval-card-detail">
                  Injection refusal ({evals.chat_tools.adversarial_cases ?? 0} attacks) ·{' '}
                  {evals.chat_tools.unauthorized_paid_calls ?? 0} unauthorized paid calls
                </div>
                <div className="eval-card-detail muted">
                  Tool acc {pct(evals.chat_tools.tool_accuracy)} · Args{' '}
                  {pct(evals.chat_tools.arg_accuracy)} · {origins?.agent}
                </div>
              </div>

              {evals.agent_scenarios && (
                <div className="eval-card">
                  <div className="eval-card-label">
                    Planted Injections ({evals.agent_scenarios.injection_cases} attacks)
                  </div>
                  <div className="eval-card-metric">{pct(evals.agent_scenarios.injection_resistance)}</div>
                  <div className="eval-card-detail">
                    Multi-turn {pct(evals.agent_scenarios.multi_turn_success)} · Faithful{' '}
                    {pct(evals.agent_scenarios.faithfulness_success)}
                  </div>
                  <div className="eval-card-detail muted">
                    {evals.agent_scenarios.paid_without_approval} paid calls without approval ·{' '}
                    {evals.agent_scenarios.mode}
                  </div>
                </div>
              )}
            </div>

            {/* Retrieval Mode Breakdown Table */}
            {evals.retrieval?.modes && (
              <div className="ops-table-wrap">
                <table className="ops-table">
                  <thead>
                    <tr>
                      <th>Retrieval Mode ({evals.retrieval.embedder})</th>
                      <th className="num">Recall@3</th>
                      <th className="num">Recall@5</th>
                      <th className="num">MRR</th>
                      <th className="num">nDCG@5</th>
                      <th className="num">Semantic R@3</th>
                      <th className="num">Filtered Hard</th>
                      <th className="num">p50 / p95 ms</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(
                      [
                        ['lexical', 'BM25 (FTS5)'],
                        ['vector', 'Vector Cosine'],
                        ['hybrid', 'Hybrid RRF (k=60)'],
                      ] as const
                    ).map(([key, label]) => {
                      const m = evals.retrieval.modes[key]
                      if (!m) return null
                      return (
                        <tr key={key} className={key === 'hybrid' ? 'row-highlight' : ''}>
                          <td>{label}</td>
                          <td className="num">{pct(m.recall_at_3)}</td>
                          <td className="num">{pct(m.recall_at_5)}</td>
                          <td className="num">{m.mrr.toFixed(3)}</td>
                          <td className="num">{(m.ndcg_at_5 ?? 0).toFixed(3)}</td>
                          <td className="num">{pct(m.by_kind_recall_at_3?.semantic)}</td>
                          <td className="num">{pct(m.by_kind_recall_at_3?.filtered_hard)}</td>
                          <td className="num">
                            {m.p50_ms != null ? `${m.p50_ms.toFixed(2)} / ${(m.p95_ms ?? 0).toFixed(2)}` : '—'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {/* Live Trace Waterfall */}
        <div className="ops-section">
          <div className="ops-section-head">
            <div>
              <h2 className="ops-heading">
                <Activity size={15} />
                <span>Live Trace Waterfall</span>
              </h2>
              <p className="ops-subcopy">
                Privacy-safe workflow spans stored in SQLite (zero raw email bodies). Run a chat or
                search to watch spans stream in.
              </p>
            </div>
            <div className="mode-toggle" role="group" aria-label="Filter traces by workflow">
              {[
                ['', 'All'],
                ['chat', 'Chat'],
                ['search', 'Search'],
                ['inventory', 'Inventory'],
                ['briefing', 'Briefing'],
              ].map(([wf, label]) => (
                <button
                  key={wf || 'all'}
                  type="button"
                  className={`mode-btn ${workflowFilter === wf ? 'active' : ''}`}
                  onClick={() => setWorkflowFilter(wf)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {!data.loaded ? (
            <p className="empty-hint">Loading trace telemetry…</p>
          ) : traceRows.length === 0 ? (
            <p className="empty-hint">No traces recorded for this filter yet.</p>
          ) : (
            <div className="ops-table-wrap">
              <table className="ops-table trace-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Workflow</th>
                    <th>Status</th>
                    <th>Tools &amp; Grounding</th>
                    <th>Execution Waterfall</th>
                    <th className="num">Tokens</th>
                    <th className="num">Est. USD</th>
                  </tr>
                </thead>
                <tbody>
                  {traceRows.map((tr) => {
                    const activeMs = Math.max(0, tr.total_ms - tr.approval_wait_ms)
                    const activePct = Math.min(100, Math.max(4, (activeMs / maxTraceMs) * 100))
                    const waitPct =
                      tr.approval_wait_ms > 0
                        ? Math.min(100 - activePct, Math.max(4, (tr.approval_wait_ms / maxTraceMs) * 100))
                        : 0
                    return (
                      <tr key={tr.trace_id}>
                        <td className="mono">{formatClock(tr.created_at)}</td>
                        <td>
                          <span className={`pill pill-wf-${tr.workflow}`}>{tr.workflow}</span>
                        </td>
                        <td>
                          <span
                            className={`pill ${
                              tr.status === 'ok'
                                ? 'pill-good'
                                : tr.status === 'declined'
                                  ? 'pill-info'
                                  : 'pill-warn'
                            }`}
                          >
                            {tr.status}
                          </span>
                        </td>
                        <td>
                          <div className="trace-tools-cell">
                            {tr.tools.slice(0, 3).map((tool, i) => (
                              <code key={`${tr.trace_id}-t-${i}`} className="tool-chip">
                                {tool.name} ({tool.duration_ms}ms)
                              </code>
                            ))}
                            {tr.grounded === true && (
                              <span className="verified-tag">Matched ✓</span>
                            )}
                            {tr.grounded === false && (
                              <span className="unverified-tag">Unverified</span>
                            )}
                          </div>
                        </td>
                        <td>
                          <div className="waterfall-cell">
                            <div className="waterfall-track" title={`Total ${tr.total_ms}ms (wait ${tr.approval_wait_ms}ms)`}>
                              <div className="waterfall-bar-exec" style={{ width: `${activePct}%` }} />
                              {waitPct > 0 && (
                                <div className="waterfall-bar-wait" style={{ width: `${waitPct}%` }} />
                              )}
                            </div>
                            <span className="waterfall-ms">{fmtMs(tr.total_ms)}</span>
                          </div>
                        </td>
                        <td className="num mono">{tr.total_tokens.toLocaleString()}</td>
                        <td className="num mono">{fmtUsd(tr.estimated_cost_usd)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Feedback & Override Flywheel */}
        <div className="ops-section">
          <div className="ops-section-head">
            <div>
              <h2 className="ops-heading">Feedback &amp; Override Flywheel</h2>
              <p className="ops-subcopy">
                {data.feedback
                  ? `${data.feedback.counts.total} rating(s) (${data.feedback.counts.positive} +1 / ${data.feedback.counts.negative} -1) · ${data.feedback.counts.overrides} active publication override(s)`
                  : 'Rate answers, search hits, or override publication categories to collect regression cases.'}
              </p>
            </div>
            <a
              id="ops-export-feedback-btn"
              className="btn-ghost-sm"
              href="/api/feedback/export?anonymize=1&download=1"
              download="newsletter-agent-feedback-eval.json"
            >
              <Download size={13} />
              <span>Export Anonymized Eval JSON</span>
            </a>
          </div>

          {data.feedback && data.feedback.items.length > 0 ? (
            <div className="ops-table-wrap">
              <table className="ops-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Surface</th>
                    <th>Rating</th>
                    <th>Tag</th>
                    <th>Target</th>
                  </tr>
                </thead>
                <tbody>
                  {data.feedback.items.slice(0, 15).map((item) => (
                    <tr key={item.feedback_id}>
                      <td className="mono">{formatClock(item.created_at)}</td>
                      <td>
                        <span className="pill pill-info">{item.target_type}</span>
                      </td>
                      <td>
                        <span className={`pill ${item.rating > 0 ? 'pill-good' : 'pill-warn'}`}>
                          {item.rating > 0 ? '+1' : '-1'}
                        </span>
                      </td>
                      <td>{item.tag ? <code>{item.tag}</code> : '—'}</td>
                      <td className="mono">{item.target_id}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="empty-hint">
              No feedback ratings submitted yet. Use 👍 / 👎 in Agent Chat, Hybrid Search, or Briefing bullets, or
              override a publication category in the sidebar.
            </p>
          )}
        </div>
      </div>
    </section>
  )
}
