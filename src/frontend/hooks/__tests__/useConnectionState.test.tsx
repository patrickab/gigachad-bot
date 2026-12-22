// `useConnectionState` tracks the aggregate state of the data layer's streams, `useIsBackendDown` confirms an outage.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, render, screen } from "@testing-library/react"
import { createReconnectingStream, type StreamDefinition, type StreamLink } from "@/lib/client"
import { useConnectionState, useIsBackendDown } from "../useConnectionState"

function Probe() {
  return <p data-testid="state">{useConnectionState()}</p>
}

function OutageProbe() {
  return <p data-testid="down">{String(useIsBackendDown())}</p>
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

describe("useIsBackendDown", () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.useRealTimers() })

  /** Renders the probe with one stream that just dropped, while the backend answers requests with `status()`. */
  async function renderWithDroppedStream(status: () => number) {
    const fetchStub = vi.fn(async () => new Response("{}", { status: status() }))
    vi.stubGlobal("fetch", fetchStub)
    render(<OutageProbe />)
    const stream = droppingStream()
    let unsubscribe = () => {}
    await act(async () => {
      unsubscribe = createReconnectingStream(stream.definition).subscribe({ onFrame: () => {} })
    })
    expect(fetchStub).not.toHaveBeenCalled()
    await act(async () => { stream.latest().link.dropped(); await vi.advanceTimersByTimeAsync(0) })
    expect(fetchStub).toHaveBeenCalled()
    return () => act(() => unsubscribe())
  }

  it("ignores a failing stream while the backend answers", async () => {
    const stop = await renderWithDroppedStream(() => 200)
    expect(screen.getByTestId("down").textContent).toBe("false")
    stop()
  })

  it("reports an outage until the backend answers again", async () => {
    let status = 502
    const stop = await renderWithDroppedStream(() => status)
    expect(screen.getByTestId("down").textContent).toBe("true")
    status = 200
    await act(async () => { await vi.advanceTimersByTimeAsync(2_000) })
    expect(screen.getByTestId("down").textContent).toBe("false")
    stop()
  })
})
