// The floating shell when its terminal library cannot be fetched: retried, then reported with a working restart.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { ShellTerminals } from "../ShellTerminal"

const library = vi.hoisted(() => ({ isReachable: false, loadCount: 0 }))
vi.mock("@xterm/xterm/css/xterm.css", () => ({}))
vi.mock("@xterm/xterm", () => {
  library.loadCount += 1
  if (!library.isReachable) throw new Error("Failed to load chunk")
  return {
    Terminal: class {
      options = {}
      parser = { registerOscHandler() {} }
      loadAddon() {}
      onData() {}
      onBinary() {}
      onResize() {}
      attachCustomKeyEventHandler() {}
      focus() {}
      dispose() {}
    },
  }
})
vi.mock("@xterm/addon-fit", () => ({ FitAddon: class { fit() {} } }))
vi.mock("@xterm/addon-webgl", () => ({ WebglAddon: class {} }))
vi.mock("@xterm/addon-web-links", () => ({ WebLinksAddon: class {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useHostAccess: () => true }))

const openedSockets: string[] = []
class FakeSocket {
  constructor(url: string) { openedSockets.push(url) }
  close() {}
}

/** Pass the waits between load attempts without spending them. */
const passRetryDelay = () => act(() => vi.advanceTimersByTimeAsync(1000))

beforeEach(() => {
  vi.useFakeTimers()
  // jsdom has no canvas, which the terminal colours are read through
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null)
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

it("reports a terminal library that cannot be loaded, and restarting opens the shell once it can", async () => {
  render(<ShellTerminals activeTabId="tab-1" tabIds={["tab-1"]} />)
  fireEvent.keyDown(document.body, { key: "t" })
  await vi.waitFor(async () => {
    await passRetryDelay()
    expect(screen.getByText("Could not load the terminal.")).toBeInTheDocument()
  }, { timeout: 10_000 })
  expect(library.loadCount).toBeGreaterThan(1)
  expect(openedSockets).toHaveLength(0)

  library.isReachable = true
  fireEvent.click(screen.getByRole("button", { name: "Restart terminal" }))
  expect(screen.queryByText("Could not load the terminal.")).toBeNull()
  await vi.waitFor(async () => {
    await passRetryDelay()
    expect(openedSockets).toHaveLength(1)
  }, { timeout: 10_000 })
  expect(screen.queryByRole("button", { name: "Restart terminal" })).toBeNull()
})
