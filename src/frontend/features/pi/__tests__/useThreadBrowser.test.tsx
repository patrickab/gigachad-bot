// When the agent's browser tab opens and closes and when its stream runs (`useThreadBrowser.tsx`), over a faked thread and stream.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"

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
vi.mock("@/lib/client", () => ({ openThreadBrowser: fake.open }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
import { Globe } from "lucide-react"
import { FilePanelProvider, FilePanelSlot, FilePanelToggle, PinnedPanel } from "@/features/editor/FilePanel"
import { useThreadBrowser } from "../useThreadBrowser"

function Harness() {
  const { panel, openButton } = useThreadBrowser("thread-1")
  return (
    <>
      {openButton}
      {panel}
      <PinnedPanel id="other" label="Other" icon={Globe} order={9}>Other content</PinnedPanel>
    </>
  )
=======
import { FilePanelProvider, FilePanelSlot, FilePanelToggle } from "@/features/editor/FilePanel"
import { useThreadBrowser } from "../useThreadBrowser"

function Harness() {
  return useThreadBrowser("thread-1")
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
}

const tab = () => <FilePanelProvider><Harness /><FilePanelToggle /><FilePanelSlot /></FilePanelProvider>

/** The thread with one browser call: running, or answered; the turn runs as long as the call unless told otherwise. */
function setBrowserCall(isRunning: boolean, isTurnRunning = isRunning) {
  fake.thread = {
    summary: { status: isTurnRunning ? "running" : "idle" },
    thread: { transcript: { items: [{ kind: "toolCall", toolName: "browser", ...(!isRunning && { result: {} }) }] } },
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
  cleanup()
  vi.clearAllMocks()
  vi.unstubAllGlobals()
})

it("stays closed for an earlier browser call and opens, starting the browser, on the user's click", () => {
  setBrowserCall(false)
  render(tab())
  expect(panel()).not.toBeInTheDocument()
  expect(fake.open).not.toHaveBeenCalled()

  fireEvent.click(screen.getByRole("button", { name: "Open file panel" }))
  fireEvent.click(screen.getByRole("button", { name: "Browser" }))
  expect(panel()).toBeInTheDocument()
  expect(fake.start).toHaveBeenCalled()
})

it("streams only while the Browser tab is shown in an expanded panel", () => {
  setBrowserCall(true)
  render(tab())
  expect(fake.openStreams).toBe(1)

  fireEvent.click(screen.getByRole("button", { name: "Close file panel" }))
  expect(fake.openStreams).toBe(0)
  fireEvent.click(screen.getByRole("button", { name: "Open file panel" }))
  expect(fake.openStreams).toBe(1)

  fireEvent.click(screen.getByRole("tab", { name: "Other" }))
  expect(fake.openStreams).toBe(0)
  fireEvent.click(screen.getByRole("tab", { name: /Agent/ }))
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
