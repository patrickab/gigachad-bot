// `useConnectionState`: a rendered component tracks the aggregate state of the data layer's streams.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, render, screen } from "@testing-library/react"
import { createReconnectingStream, type StreamDefinition, type StreamLink } from "@/lib/client"
import { useConnectionState } from "../useConnectionState"

function Probe() {
  return <p data-testid="state">{useConnectionState()}</p>
}

interface Attempt {
  link: StreamLink<string, number>
  isClosed: boolean
}

/** A stream whose every connection drops at once, driving the aggregate through its states. */
function droppingStream() {
  const attempts: Attempt[] = []
  const definition: StreamDefinition<string, number> = {
    connect(_cursor, link) {
      const attempt: Attempt = { link, isClosed: false }
      attempts.push(attempt)
      return { close: () => { attempt.isClosed = true } }
    },
    backoff: { initialMs: 100, maxMs: 400 },
  }
  return { attempts, definition, latest: () => attempts[attempts.length - 1] }
}

describe("useConnectionState", () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => { cleanup(); vi.useRealTimers() })

  it("tracks the aggregate from connecting through offline and back to open", () => {
    render(<Probe />)
    expect(screen.getByTestId("state").textContent).toBe("open")

    const stream = droppingStream()
    let unsubscribe = () => {}
    act(() => {
      unsubscribe = createReconnectingStream(stream.definition).subscribe({ onFrame: () => {} })
    })
    expect(screen.getByTestId("state").textContent).toBe("connecting")

    act(() => stream.latest().link.dropped())
    expect(screen.getByTestId("state").textContent).toBe("reconnecting")

    act(() => { vi.advanceTimersByTime(100); stream.latest().link.dropped() })
    act(() => { vi.advanceTimersByTime(200); stream.latest().link.dropped() })
    expect(screen.getByTestId("state").textContent).toBe("offline")

    act(() => { vi.advanceTimersByTime(400); stream.latest().link.opened() })
    expect(screen.getByTestId("state").textContent).toBe("open")

    act(() => unsubscribe())
    expect(screen.getByTestId("state").textContent).toBe("open")
    expect(stream.latest().isClosed).toBe(true)
  })
})
