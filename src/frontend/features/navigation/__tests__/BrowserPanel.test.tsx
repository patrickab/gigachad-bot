// Who gets a key pressed on the agent's browser: the page alone while the user holds control, else the app's shortcuts.
// Lies here, not beside the panel: it needs the real TabManager, and `features/pi` may not import `features/navigation`.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { createRef } from "react"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { installClickHints } from "@gigachad/chat-ui/hints"
import { useAltKeyPicker } from "@/components/ui/CommandPicker"
import { TabManager, type TabManagerHandle } from "@/features/navigation/TabManager"
import { nextTab } from "@/features/navigation/tabs"
import type { Tab } from "@/contexts/TabContext"
import type { BrowserStatus } from "@/lib/client"
import { BrowserPanel } from "@/features/pi/BrowserPanel"
import type { BrowserView } from "@/features/pi/useThreadBrowser"

vi.mock("@/lib/client/streams/changes", () => ({ subscribeToChanges: () => () => {} }))
vi.mock("@/contexts/ProjectContext", () => ({ useDisplayName: () => () => undefined }))

const TAB = { key: "Tab", code: "Tab" }
const ALT_W = { key: "w", code: "KeyW", altKey: true }
const ALT_A = { key: "a", code: "KeyA", altKey: true }

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

function browserView(isHeldByYou: boolean, sendInput: BrowserView["sendInput"]): BrowserView {
  const status: BrowserStatus = {
    isRunning: true, holder: isHeldByYou ? "human" : "agent", isHeldByYou, isAgentActing: false, lastAgentActionAt: null,
  }
  return {
    connection: { state: "open", closeReason: null },
    status,
    deviceSize: { width: 960, height: 600 },
    pages: [],
    canvasRef: () => {},
    sendInput,
    setControl: () => {},
    setViewport: () => {},
    readPage: async () => null, start: () => {},
  }
}

function PickerProbe() {
  return useAltKeyPicker("a").open ? <p>picker open</p> : null
}

/** The app's two tabs, the second in front, beside the agent's browser, whose first frame arrives after control was taken. */
function mount({ isHeldByYou }: { isHeldByYou: boolean }) {
  const manager = createRef<TabManagerHandle>()
  const onActiveTabChange = vi.fn<(tab: Tab) => void>()
  const sendInput = vi.fn<BrowserView["sendInput"]>()
  const browser = browserView(isHeldByYou, sendInput)
  const app = (view: BrowserView) => (
    <>
      <TabManager ref={manager} onActiveTabChange={onActiveTabChange}>{null}</TabManager>
      <PickerProbe />
      <BrowserPanel browser={view} onShownChange={() => {}} />
    </>
  )
  const { rerender } = render(app({ ...browser, deviceSize: null }))
  rerender(app(browser))
  act(() => manager.current!.openTab(nextTab()))
  return {
    canvas: screen.getByLabelText("Agent browser"),
    sendInput,
    openTabIds: () => manager.current!.getTabs().map((tab) => tab.id),
    frontTabId: () => onActiveTabChange.mock.lastCall![0].id,
  }
}

describe("a key on the browser's canvas while control is held", () => {
  it.each([["Tab", TAB], ["Alt+W", ALT_W]])("%s reaches the page and leaves the app's tabs alone", (_name, key) => {
    const { canvas, sendInput, openTabIds, frontTabId } = mount({ isHeldByYou: true })
    const before = { open: openTabIds(), front: frontTabId() }
    fireEvent.keyDown(canvas, key)
    fireEvent.keyUp(canvas, key)
    expect(sendInput.mock.calls.map(([input]) => input)).toMatchObject([
      { eventType: "keyDown", key: key.key, code: key.code },
      { eventType: "keyUp", key: key.key, code: key.code },
    ])
    expect({ open: openTabIds(), front: frontTabId() }).toEqual(before)
  })

  it("opens no picker of the app", () => {
    const { canvas, sendInput } = mount({ isHeldByYou: true })
    fireEvent.keyDown(canvas, ALT_A)
    expect(sendInput).toHaveBeenCalledOnce()
    expect(screen.queryByText("picker open")).toBeNull()
  })

  it("types an f into the page instead of opening the click hints", () => {
    const uninstallHints = installClickHints()
    try {
      const { canvas, sendInput } = mount({ isHeldByYou: true })
      fireEvent.keyDown(canvas, { key: "f", code: "KeyF" })
      expect(sendInput).toHaveBeenCalledExactlyOnceWith({ type: "input_keyboard", eventType: "keyDown", key: "f", code: "KeyF", text: "f" })
      expect(document.querySelector(".gc-hints")).toBeNull()
    } finally {
      uninstallHints()
    }
  })
})

describe("a key on the browser's canvas without control", () => {
  it("Tab switches the app's tab", () => {
    const { canvas, sendInput, openTabIds, frontTabId } = mount({ isHeldByYou: false })
    fireEvent.keyDown(canvas, TAB)
    expect(frontTabId()).toBe(openTabIds()[0])
    expect(sendInput).not.toHaveBeenCalled()
  })

  it("Alt+W closes the app's tab in front", () => {
    const { canvas, sendInput, openTabIds } = mount({ isHeldByYou: false })
    const [first] = openTabIds()
    fireEvent.keyDown(canvas, ALT_W)
    expect(openTabIds()).toEqual([first])
    expect(sendInput).not.toHaveBeenCalled()
  })

  it("Alt+A opens the app's picker", () => {
    const { canvas } = mount({ isHeldByYou: false })
    fireEvent.keyDown(canvas, ALT_A)
    expect(screen.getByText("picker open")).toBeInTheDocument()
  })
})
