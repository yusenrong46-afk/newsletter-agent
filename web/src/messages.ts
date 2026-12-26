import type { AgentEvent, ChatMessage, EvalsResponse, VerificationInfo } from './types'

/** The server's final answer replaces the streamed draft: links are removed only after the last token. */
export function applyDone(msg: ChatMessage, event: Extract<AgentEvent, { type: 'done' }>): ChatMessage {
  return {
    ...msg,
    content: event.answer,
    citations: event.citations || [],
    usage: event.usage,
    verification: event.verification,
    telemetry: event.telemetry,
    streaming: false,
  }
}

export interface GroundingBadge {
  tone: 'verified' | 'unverified'
  label: string
  title: string
}

/** What the badge may claim. Nothing is shown when there was nothing to check. */
export function groundingBadge(verification: VerificationInfo | undefined): GroundingBadge | null {
  if (!verification || verification.grounded === null) return null
  if (verification.grounded) {
    return {
      tone: 'verified',
      label: 'Figures & sources match ✓',
      title: 'Every figure and publication named here appears in tool output. Checked in Python, not by a model.',
    }
  }
  const items = [...(verification.unsupported_figures ?? []), ...(verification.unsupported_publications ?? [])]
  return {
    tone: 'unverified',
    label: items.length ? `Not in your data: ${items.join(', ')}` : 'Sources do not match',
    title: 'Part of this answer could not be matched to tool output.',
  }
}

/** Which model produced each scorecard, so an offline stand-in is never shown as the real model. */
export function evalOrigins(evals: EvalsResponse): { retrieval: string; agent: string } {
  const offlineRetrieval = evals.retrieval?.is_offline_standin ?? evals.retrieval?.embedder?.startsWith('offline')
  const agentMode = evals.chat_tools?.mode ?? 'offline'
  return {
    retrieval: offlineRetrieval ? 'offline stand-in' : evals.retrieval.embedder,
    agent: agentMode === 'offline' ? 'offline router' : agentMode,
  }
}
