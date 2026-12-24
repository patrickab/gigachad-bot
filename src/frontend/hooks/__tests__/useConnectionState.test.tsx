// `useIsBackendDown` confirms an outage once the data layer's aggregate state (`useConnectionState`) reports a dropped stream.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, render, screen } from "@testing-library/react"
import { createReconnectingStream, type StreamDefinition, type StreamLink } from "@/lib/client"
import { useIsBackendDown } from "../useConnectionState"

function OutageProbe() {
  return <p data-testid="down">{String(useIsBackendDown())}</p>
}

/** A stream whose connection the test drops. */
function droppingStream() {
  const links: StreamLink<string, number>[] = []
  const definition: StreamDefinition<string, number> = {
    connect(_cursor, link) {
      links.push(link)
      return { close: () => {} }
    },
    backoff: { initialMs: 100, maxMs: 400 },
  }
  return { definition, drop: () => links.at(-1)!.dropped() }
}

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
    await act(async () => { stream.drop(); await vi.advanceTimersByTimeAsync(0) })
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
