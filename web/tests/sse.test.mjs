import assert from 'node:assert/strict'
import test from 'node:test'
import { createSseParser } from '../src/sse.ts'

test('parses SSE frames split across arbitrary chunk boundaries', () => {
  const received = []
  const parser = createSseParser((ev) => received.push(ev))

  parser.feed('event: tok')
  parser.feed('en\ndata: {"del')
  parser.feed('ta":"hello "}\n\nevent: done\ndata: {"answer":"hello "}\n\n')
  parser.flush()

  assert.deepEqual(received, [
    { type: 'token', delta: 'hello ' },
    { type: 'done', answer: 'hello ' },
  ])
})

test('handles CRLF split across chunks, comments, multi-line data, and trailing EOF frame', () => {
  const received = []
  const parser = createSseParser((ev) => received.push(ev))

  parser.feed(': keep-alive\r\n\r')
  parser.feed('\nevent: tool_result\r\ndata: {"ok":\r\ndata: true}\r\n\r\n')
  // Trailing frame with no closing blank line
  parser.feed('event: done\ndata: {"answer":"ok"}')
  parser.flush()

  assert.deepEqual(received, [
    { type: 'tool_result', ok: true },
    { type: 'done', answer: 'ok' },
  ])
})

test('ignores malformed JSON frames without disrupting subsequent events', () => {
  const received = []
  const parser = createSseParser((ev) => received.push(ev))

  parser.feed('event: token\ndata: {broken\n\nevent: done\ndata: {"answer":"recovered"}\n\n')
  parser.flush()

  assert.deepEqual(received, [{ type: 'done', answer: 'recovered' }])
})
