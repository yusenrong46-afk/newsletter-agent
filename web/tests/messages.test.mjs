import assert from 'node:assert/strict'
import test from 'node:test'
import { applyDone, evalOrigins, groundingBadge } from '../src/messages.ts'

const streamed = { id: 'a', role: 'assistant', content: 'See https://evil.example/x now', tools: [], approvals: [], citations: [], streaming: true }

test('the cleaned final answer replaces the streamed draft', () => {
  const done = applyDone(streamed, { type: 'done', answer: 'See [link] now', citations: [], usage: {} })
  assert.equal(done.content, 'See [link] now')
  assert.equal(done.streaming, false)
})

test('the badge claims only what was checked', () => {
  const base = { urls_stripped: false, citations_verified: 0, citations_dropped: 0, tools_used: 0 }
  assert.equal(groundingBadge({ ...base, grounded: null }), null)
  assert.equal(groundingBadge({ ...base, grounded: true }).tone, 'verified')
  const bad = groundingBadge({ ...base, grounded: false, unsupported_figures: ['9999'], unsupported_publications: ['Orbit Weekly'] })
  assert.equal(bad.tone, 'unverified')
  assert.match(bad.label, /9999, Orbit Weekly/)
})

test('offline scores are labelled as offline beside a real classification model', () => {
  const origins = evalOrigins({
    model: 'gpt-6-luna',
    retrieval: { embedder: 'offline-ngram-v1', is_offline_standin: true },
    chat_tools: { mode: 'offline' },
  })
  assert.deepEqual(origins, { retrieval: 'offline stand-in', agent: 'offline router' })
})
