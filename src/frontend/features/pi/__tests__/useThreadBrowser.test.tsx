// When the agent's browser tab opens and closes and when its stream runs (`useThreadBrowser.tsx`), over a faked thread and stream.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen } from "@testing-library/react"

const fake = vi.hoisted(() => ({
  thread: { summary: { status: "idle" }, thread: { transcript: { items: [] as object[] } } },
  listeners: new Set<() => void>(),
  open: vi.fn(),
  start: vi.fn(),
  openStreams: 0,
}))

vi.mock("@/features/threads/useThread", async () => {
  const { useSyncExternalStore } = await import("react")
  const subscribe = (listener: () => void) => {
    fake.listeners.add(listener)
    return () => fake.listeners.delete(listener)
  }
  return { useThreadSelector: (_id: string, select: (state: unknown) => unknown) => useSyncExternalStore(subscribe, () => select(fake.thread)) }
})
vi.mock("@/lib/client", () => ({ openThreadBrowser: fake.open, onFileMove: () => () => {}, onFileRemoval: () => () => {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { Globe } from "lucide-react"
import { FilePanelProvider, FilePanelSlot, FilePanelToggle, PinnedPanel } from "@/features/editor/FilePanel"
import type { openThreadBrowser } from "@/lib/client"
import { useThreadBrowser } from "../useThreadBrowser"

const pageButton = (agentPage: string) => <span>Page {agentPage}</span>

function Harness({ hasOtherTab }: { hasOtherTab: boolean }) {
  const browser = useThreadBrowser("thread-1")
  return (
    <>
      {browser}
      {hasOtherTab && <PinnedPanel id="other" label="Other" icon={Globe} place="view">Other content</PinnedPanel>}
    </>
  )
}

const tab = ({ hasOtherTab = false } = {}) => <FilePanelProvider><Harness hasOtherTab={hasOtherTab} /><FilePanelToggle /><FilePanelSlot /></FilePanelProvider>

/** The thread with one browser call: running, or answered; the turn runs as long as the call unless told otherwise. */
function setBrowserCall(isRunning: boolean, isTurnRunning = isRunning, calledAt = new Date().toISOString()) {
  fake.thread = {
    summary: { status: isTurnRunning ? "running" : "idle" },
    thread: { transcript: { items: [{ kind: "toolCall", toolName: "browser", calledAt, ...(!isRunning && { result: {} }) }] } },
  }
  act(() => fake.listeners.forEach((notify) => notify()))
}

const panel = () => screen.queryByRole("region", { name: "Browser" })
const closePanel = () => fireEvent.click(screen.getByRole("button", { name: "Close Browser" }))

beforeEach(() => {
  // Reports a size at once, as a shown panel has one
  vi.stubGlobal("ResizeObserver", class {
    constructor(private readonly report: (entries: object[]) => void) {}
    observe() { this.report([{ contentRect: { width: 800, height: 600 } }]) }
    disconnect() {}
  })
  fake.openStreams = 0
  fake.open.mockImplementation(() => {
    fake.openStreams += 1
    return { sendInput: vi.fn(), setControl: vi.fn(), setViewport: vi.fn(), start: fake.start, close: () => { fake.openStreams -= 1 } }
  })
})

afterEach(() => {
  vi.clearAllMocks()
  vi.unstubAllGlobals()
})

it("stays closed for an earlier browser call and opens, starting the browser, on the user's click", () => {
  setBrowserCall(false)
  render(tab())
  expect(panel()).not.toBeInTheDocument()
  expect(fake.open).not.toHaveBeenCalled()

  fireEvent.click(screen.getByRole("button", { name: "Open file panel" }))
  fireEvent.click(screen.getByRole("tab", { name: "Browser" }))
  expect(panel()).toBeInTheDocument()
  expect(fake.start).toHaveBeenCalled()
})

it("streams only while the Browser tab is shown in an expanded panel", () => {
  setBrowserCall(true)
  render(tab({ hasOtherTab: true }))
  expect(fake.openStreams).toBe(1)

  fireEvent.click(screen.getByRole("button", { name: "Close file panel" }))
  expect(fake.openStreams).toBe(0)
  fireEvent.click(screen.getByRole("button", { name: "Open file panel" }))
  expect(fake.openStreams).toBe(1)

  fireEvent.click(screen.getByRole("tab", { name: "Other" }))
  expect(fake.openStreams).toBe(0)
  fireEvent.click(screen.getByRole("tab", { name: "Browser" }))
  expect(fake.openStreams).toBe(1)
})

it("opens with a running browser call without starting a browser; closed by the user it waits for a later turn", () => {
  setBrowserCall(true)
  render(tab())
  expect(panel()).toBeInTheDocument()
  expect(fake.start).not.toHaveBeenCalled()

  closePanel()
  expect(panel()).not.toBeInTheDocument()
  setBrowserCall(false, true)
  setBrowserCall(true)
  expect(panel()).not.toBeInTheDocument()

  setBrowserCall(false)
  expect(panel()).not.toBeInTheDocument()
  setBrowserCall(true)
  expect(panel()).toBeInTheDocument()
})

it("leaves the panel once the agent has not used it for a while, but not while the user holds control", () => {
  vi.useFakeTimers()
  try {
    const calledAt = new Date().toISOString()
    setBrowserCall(true)
    render(tab({ hasOtherTab: true }))
    setBrowserCall(false, false, calledAt)
    act(() => vi.advanceTimersByTime(9 * 60_000))
    expect(panel()).toBeInTheDocument()

    const { onStatus } = fake.open.mock.calls[0]![1] as Parameters<typeof openThreadBrowser>[1]
    act(() => onStatus({ holder: "human", isHeldByYou: true, isAgentActing: false, lastAgentActionAt: calledAt, isRunning: true }))
    act(() => vi.advanceTimersByTime(20 * 60_000))
    expect(panel()).toBeInTheDocument()

    closePanel()
    expect(screen.queryByRole("tab", { name: "Browser" })).not.toBeInTheDocument()
    setBrowserCall(true)
    setBrowserCall(false, false, calledAt)
    expect(panel()).not.toBeInTheDocument()
    expect(screen.getByRole("tab", { name: "Other" })).toBeInTheDocument()
  } finally {
    vi.useRealTimers()
  }
})

it("stays while the agent uses it through scripts", () => {
  vi.useFakeTimers()
  try {
    const calledAt = new Date().toISOString()
    setBrowserCall(true)
    render(tab({ hasOtherTab: true }))
    setBrowserCall(false, false, calledAt)
    act(() => vi.advanceTimersByTime(9 * 60_000))
    const script = { kind: "toolCall", toolName: "codemode", calledAt: new Date().toISOString(), result: {}, nestedCalls: [{ toolName: "browser" }] }
    fake.thread.thread.transcript.items.push(script)
    act(() => fake.listeners.forEach((notify) => notify()))
    act(() => vi.advanceTimersByTime(9 * 60_000))
    expect(panel()).toBeInTheDocument()

    act(() => vi.advanceTimersByTime(2 * 60_000))
    expect(panel()).not.toBeInTheDocument()
  } finally {
    vi.useRealTimers()
  }
})

it("stays once the user opened it, also when the agent had opened it before", () => {
  vi.useFakeTimers()
  try {
    const calledAt = new Date().toISOString()
    setBrowserCall(true)
    render(tab({ hasOtherTab: true }))
    fireEvent.click(screen.getByRole("tab", { name: "Other" }))
    fireEvent.click(screen.getByRole("tab", { name: "Browser" }))
    setBrowserCall(false, false, calledAt)
    act(() => vi.advanceTimersByTime(20 * 60_000))
    expect(panel()).toBeInTheDocument()
  } finally {
    vi.useRealTimers()
  }
})

it("gives the page button the address of the page the agent is on", () => {
  function PageButtonHarness() {
    return useThreadBrowser("thread-1", pageButton)
  }
  setBrowserCall(true)
  render(<FilePanelProvider><PageButtonHarness /><FilePanelToggle /><FilePanelSlot /></FilePanelProvider>)
  const { onPages } = fake.open.mock.calls[0]![1] as Parameters<typeof openThreadBrowser>[1]
  act(() => onPages([
    { id: "t1", title: "", url: "http://127.0.0.1:8150/other", isActive: false },
    { id: "t2", title: "", url: "http://127.0.0.1:8150/notes", isActive: true },
  ]))
  expect(screen.getByText("Page http://127.0.0.1:8150/notes")).toBeInTheDocument()
})

it("opens with a running browser call after the user opened and closed the empty panel", () => {
  setBrowserCall(false)
  render(tab())
  fireEvent.click(screen.getByRole("button", { name: "Open file panel" }))
  fireEvent.click(screen.getByRole("button", { name: "Close file panel" }))

  setBrowserCall(true)
  expect(panel()).toBeInTheDocument()
  // The top bar's toggle is only there while the panel is shut
  expect(screen.queryByRole("button", { name: "Open file panel" })).not.toBeInTheDocument()
})

it("has its key after a script alone called the browser", () => {
  const script = { kind: "toolCall", toolName: "codemode", result: {}, nestedCalls: [{ toolName: "browser" }] }
  fake.thread = { summary: { status: "idle" }, thread: { transcript: { items: [script] } } }
  render(tab())
  fireEvent.keyDown(document.body, { key: "b" })
  expect(panel()).toBeInTheDocument()
})

it("shows and hides with its key, which leaves the browser open, and has none before the first browser call", () => {
  fake.thread = { summary: { status: "idle" }, thread: { transcript: { items: [] } } }
  render(tab())
  fireEvent.keyDown(document.body, { key: "b" })
  expect(panel()).not.toBeInTheDocument()

  setBrowserCall(false)
  fireEvent.keyDown(document.body, { key: "b" })
  expect(panel()).toBeInTheDocument()
  expect(fake.openStreams).toBe(1)
  fireEvent.keyDown(document.body, { key: "b" })
  expect(fake.openStreams).toBe(0)
  expect(screen.getByRole("region", { name: "Browser", hidden: true })).toBeInTheDocument()
  expect(screen.getByRole("button", { name: "Open file panel" })).toBeInTheDocument()
})
