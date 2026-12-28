// Reads the `text/event-stream` answer of a POST request, which `EventSource` cannot send, into events.
import { reportStreamMessage } from "../setup"

export interface SSEEvent {
  event: string
  data: string
}

export interface SSEStreamResult {
  abort: () => void
  [Symbol.asyncIterator]: () => AsyncIterator<SSEEvent>
}

/** No answer came to the request that opens a stream: a stream that breaks once answered throws a plain `TypeError`. */
export class UnansweredRequestError extends TypeError {}

function asUnanswered(error: unknown): never {
  if (error instanceof TypeError) throw new UnansweredRequestError(error.message, { cause: error })
  throw error
}

/** Yields the response's lines without their LF or CRLF. */
async function* readLines(res: Response): AsyncGenerator<string> {
  if (!res.body) throw new Error("No response body")
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) {
        if (buffer) yield buffer
        break
      }
      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split("\n")
      buffer = lines.pop() ?? ""
      for (const line of lines) yield line.endsWith("\r") ? line.slice(0, -1) : line
    }
  } finally {
    reader.releaseLock()
  }
}

/** Streams the events of the response `open` requests at once. Iteration throws on a non-2xx and on a broken connection. */
export function createSSEStream(open: (signal: AbortSignal) => Promise<Response>): SSEStreamResult {
  const controller = new AbortController()

  const promise = open(controller.signal).catch(asUnanswered)

  async function* iterate(): AsyncGenerator<SSEEvent> {
    const res = await promise
    if (!res.ok) {
      const text = await res.text()
      throw new Error(text || `HTTP ${res.status}`)
    }

    // SSE spec: a blank line dispatches the event, several `data:` lines join with "\n"
    let currentEvent = "message"
    let eventData: string[] = []

    function takeEvent(): SSEEvent {
      const event = { event: currentEvent, data: eventData.join("\n") }
      eventData = []
      currentEvent = "message"
      // "message" is the spec's name of an unnamed event
      reportStreamMessage(event.data, event.event === "message" ? undefined : event.event)
      return event
    }

    for await (const line of readLines(res)) {
      if (!line) {
        if (eventData.length > 0) yield takeEvent()
        continue
      }
      if (line.startsWith("event:")) {
        currentEvent = line.slice(6).trim()
        continue
      }
      if (line.startsWith("data:")) {
        // One optional space after the colon is part of the field syntax
        const d = line.startsWith("data: ") ? line.slice(6) : line.slice(5)
        eventData.push(d)
      }
    }
    if (eventData.length > 0) yield takeEvent()
  }

  return {
    abort: () => controller.abort(),
    [Symbol.asyncIterator]: () => iterate(),
  }
}
