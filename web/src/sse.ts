export interface ParsedSseEvent {
  type: string
  [key: string]: unknown
}

export interface SseParser {
  feed: (chunk: string) => void
  flush: () => void
}

/**
 * Incremental Server-Sent Events (SSE) parser for JSON payloads.
 * Handles arbitrary chunk splits (including CRLF split across chunks),
 * multi-line `data:` fields, SSE comment lines, and trailing frames at EOF.
 */
export function createSseParser(onEvent: (event: ParsedSseEvent) => void): SseParser {
  let buffer = ''
  let pendingCr = false

  const dispatchBlock = (rawBlock: string) => {
    const lines = rawBlock.split('\n')
    let eventName = 'message'
    const dataLines: string[] = []
    for (const line of lines) {
      if (!line || line.startsWith(':')) continue
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim() || 'message'
      } else if (line.startsWith('data:')) {
        const value = line.slice(5)
        dataLines.push(value.startsWith(' ') ? value.slice(1) : value)
      }
    }
    if (!dataLines.length) return
    try {
      const parsed = JSON.parse(dataLines.join('\n')) as Record<string, unknown>
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        onEvent({ type: eventName, ...parsed })
      }
    } catch {
      // Ignore malformed JSON chunks
    }
  }

  const drainBlocks = () => {
    let boundary = buffer.indexOf('\n\n')
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary)
      buffer = buffer.slice(boundary + 2)
      if (block.trim()) dispatchBlock(block)
      boundary = buffer.indexOf('\n\n')
    }
  }

  return {
    feed(chunk: string) {
      if (!chunk) return
      let text = chunk
      if (pendingCr) {
        pendingCr = false
        if (text.startsWith('\n')) {
          text = text.slice(1)
        }
      }
      if (text.endsWith('\r')) {
        pendingCr = true
        text = text.slice(0, -1)
      }
      const normalized = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n')
      buffer += pendingCr ? `${normalized}\n` : normalized
      drainBlocks()
    },
    flush() {
      pendingCr = false
      drainBlocks()
      if (buffer.trim()) {
        dispatchBlock(buffer)
        buffer = ''
      }
    },
  }
}
