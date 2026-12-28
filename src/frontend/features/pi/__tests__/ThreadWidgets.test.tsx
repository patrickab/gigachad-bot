// A thread's widgets (`ThreadWidgets.tsx`): the transcript row, the panel tab and which versions open by themselves.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { LiveThreadState } from "@/lib/client"
import type { UiPart } from "@/lib/domain/threads"

const live = vi.hoisted(() => {
  let state: unknown
  const listeners = new Set<() => void>()
  return {
    store: {
      get: () => state,
      subscribe: (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener) } },
    },
    attach: () => () => {},
    set: (next: unknown) => { state = next; listeners.forEach((listener) => listener()) },
  }
})
const reportWidgetError = vi.hoisted(() => vi.fn(async () => {}))
vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<object>(), liveThread: () => live, reportWidgetError }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { PenLine } from "lucide-react"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { FilePanelProvider, FilePanelSlot, PinnedPanel } from "@/features/editor/FilePanel"
import { renderUiPart, type UiPartItem } from "@/features/threads/renderers"
vi.mock("@/features/editor/RootFileView", () => ({ FilePreview: ({ path }: { path: string }) => <p>shows {path}</p> }))

import { ThreadWidgets } from "../ThreadWidgets"

const LATER = new Date(Date.now() + 60_000).toISOString()
const EARLIER = new Date(Date.now() - 60_000).toISOString()

function version(callId: string, at: string, html: string, title = "Costs"): UiPart {
  return { callId, tool: "show_widget", at, content: { widget: "w1", title, html } }
}

const setParts = (uiParts: UiPart[], hasLoadedUiParts = true) => live.set({ isLoaded: true, hasLoadedUiParts, thread: { uiParts } } as unknown as LiveThreadState)

function renderThread(rows: UiPart[], isActive = true, cover: ReactNode = null) {
  return render(
    <TabContext.Provider value={{ tab: { id: "tab-1" }, isActive } as TabContextValue}>
      <FilePanelProvider>
        <ThreadWidgets threadId="t1">
          {rows.map((part) => <div key={part.callId}>{renderUiPart({ ...part, kind: "uiPart", itemId: part.callId } as UiPartItem, () => null)}</div>)}
        </ThreadWidgets>
        {cover}
        <FilePanelSlot />
      </FilePanelProvider>
    </TabContext.Provider>,
  )
}

const frame = () => screen.queryByTitle("Costs") as HTMLIFrameElement | null

beforeEach(() => vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} }))
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

it("opens a loaded widget only on a click, sandboxed, and closes it again", () => {
  const part = version("v1", EARLIER, "<p>12</p>")
  setParts([part])
  renderThread([part])
  expect(frame()).toBeNull()

  fireEvent.click(screen.getByRole("button", { name: "Costs" }))
  expect(frame()?.getAttribute("sandbox")).toBe("allow-scripts")
  expect(frame()?.srcdoc).toContain("<p>12</p>")

  fireEvent.click(screen.getByRole("button", { name: "Close Costs" }))
  expect(frame()).toBeNull()
})

it("opens a version that arrives live and updates the open tab", () => {
  setParts([])
  renderThread([])
  act(() => setParts([version("v1", LATER, "<p>12</p>")]))
  expect(frame()?.srcdoc).toContain("<p>12</p>")

  act(() => setParts([version("v1", LATER, "<p>12</p>"), version("v2", LATER, "<p>13</p>")]))
  expect(frame()?.srcdoc).toContain("<p>13</p>")
})

it("leaves a canvas over the panel when a version arrives, until its row is clicked", () => {
  const part = version("v1", LATER, "<p>12</p>")
  setParts([])
  renderThread([part], true, <PinnedPanel id="canvas" label="Canvas" icon={PenLine} place="view" isHeld revealKey="1">drawing</PinnedPanel>)
  act(() => setParts([part]))
  expect(frame()).not.toBeNull()
  expect(screen.getByText("drawing").closest(".hidden")).toBeNull()
  fireEvent.click(screen.getAllByRole("button", { name: "Costs" }).find((button) => !button.closest("aside"))!)
  expect(screen.getByText("drawing").closest(".hidden")).not.toBeNull()
})

it.each([
  { clock: "ahead of", loadedAt: LATER, arrivedAt: LATER },
  { clock: "behind", loadedAt: EARLIER, arrivedAt: EARLIER },
])("opens only what arrives after the thread's parts were loaded, with a server clock $clock the browser's", ({ loadedAt, arrivedAt }) => {
  setParts([], false)
  renderThread([])
  const loaded = version("v1", loadedAt, "<p>12</p>")
  act(() => setParts([loaded]))
  expect(frame()).toBeNull()

  act(() => setParts([loaded, version("v2", arrivedAt, "<p>13</p>")]))
  expect(frame()?.srcdoc).toContain("<p>13</p>")
})

it("opens nothing by itself while the tab is in the background", () => {
  setParts([])
  renderThread([], false)
  act(() => setParts([version("v1", LATER, "<p>12</p>")]))
  expect(frame()).toBeNull()
})

it("links the page in a browser tab of its own", () => {
  const part = version("v1", EARLIER, "<p>12</p>")
  setParts([part])
  renderThread([part])

  const link = screen.getByRole("link", { name: "Open Costs in a new browser tab" })
  expect(link.getAttribute("href")).toMatch(/\/threads\/t1\/widgets\/w1\/page$/)
})

it("reports a script error of the open widget, from its own frame only", () => {
  setParts([])
  renderThread([])
  act(() => setParts([version("v1", LATER, "<script>x()</script>")]))

  const data = { type: "gigachad:html-frame-error", message: "x is not defined (line 1)" }
  window.dispatchEvent(new MessageEvent("message", { data, source: window }))
  expect(reportWidgetError).not.toHaveBeenCalled()
  window.dispatchEvent(new MessageEvent("message", { data, source: frame()?.contentWindow }))
  expect(reportWidgetError).toHaveBeenCalledExactlyOnceWith("t1", "w1", "x is not defined (line 1)")
})

it("shows a file that arrives live in a tab of its own, once per file", async () => {
  setParts([])
  renderThread([])
  const shown = (callId: string): UiPart => ({ callId, tool: "show_preview", at: LATER, content: { title: "Plan", file: "/w/plan.md" } })
  act(() => setParts([shown("p1"), shown("p2")]))

  expect(await screen.findAllByText("shows /w/plan.md")).toHaveLength(1)
})
