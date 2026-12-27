// What a phone session shows: the transcript's card opens it full screen above the chat, an edit updates it, and closing keeps the page.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { useSyncExternalStore } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { ThreadWorkspaceState, UiPart } from "@/lib/domain/threads"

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
const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), selectThreadPreview: vi.fn() }))
const fetchThreadPlot = vi.hoisted(() => vi.fn(async () => ({ data: [], layout: {} })))
const reportWidgetError = vi.hoisted(() => vi.fn(async () => {}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<object>(), liveThread: () => live, reportWidgetError, fetchThreadPlot }))
vi.mock("@/components/content/PlotElement", () => ({ PlotElement: ({ name }: { name: string }) => <p>draws {name}</p> }))
vi.mock("@/features/editor/RootFileView", () => ({ FilePreview: ({ path }: { path: string }) => <p>shows {path}</p> }))
// Next follows the browser's address; here every render reads it, and the wrapper below renders on its changes
vi.mock("next/navigation", () => ({ useSearchParams: () => new URLSearchParams(window.location.search), useRouter: () => ({}) }))

import { OpenShownContext, useShown } from "../thread/shown"
import { ShownView } from "../thread/ShownView"
import { TranscriptItemView, TranscriptThreadContext } from "../thread/transcriptParts"

const addressListeners = new Set<() => void>()
const noteAddress = () => act(() => addressListeners.forEach((listener) => listener()))

function part(callId: string, tool: string, content: object): UiPart {
  return { callId, tool, at: "2026-01-01T00:00:00Z", content } as UiPart
}

const widget = (callId: string, html: string) => part(callId, "show_widget", { widget: "w1", title: "Costs", html })
const file = part("f1", "show_preview", { title: "Report", file: "/git/repo/report.md" })
const setParts = (uiParts: UiPart[]) => live.set({ isLoaded: true, thread: { uiParts } })

function Session({ parts }: { parts: UiPart[] }) {
  useSyncExternalStore((listener) => { addressListeners.add(listener); return () => { addressListeners.delete(listener) } }, () => window.location.href)
  const { shown, open, close } = useShown()
  return (
    <>
      <textarea aria-label="Message" />
      <OpenShownContext value={open}>
        {parts.map((item) => <TranscriptItemView key={item.callId} item={{ ...item, kind: "uiPart", itemId: item.callId }} />)}
      </OpenShownContext>
      <button onClick={() => open({ kind: "preview" })}>App</button>
      {shown && <ShownView shown={shown} threadId="t1" onClose={close} />}
    </>
  )
}

const press = (name: string | RegExp) => { fireEvent.click(screen.getByRole("button", { name })); noteAddress() }
/** The browser's Back, which jsdom answers later. */
async function goBack(leave: () => void) {
  const left = new Promise((resolve) => window.addEventListener("popstate", resolve, { once: true }))
  leave()
  await left
  noteAddress()
}
const frame = () => screen.queryByTitle("Costs") as HTMLIFrameElement | null

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
  window.history.replaceState(null, "", "/m/thread?id=t1")
})
afterEach(() => { cleanup(); vi.clearAllMocks(); vi.unstubAllGlobals() })

it("opens a widget sandboxed, follows the agent's edit, and Back leaves the chat with its draft", async () => {
  setParts([widget("v1", "<p>12</p>")])
  render(<Session parts={[widget("v1", "<p>12</p>")]} />)
  fireEvent.change(screen.getByLabelText("Message"), { target: { value: "half a thought" } })
  press(/Costs/)
  expect(frame()?.getAttribute("sandbox")).toBe("allow-scripts")
  expect(frame()?.srcdoc).toContain("<p>12</p>")

  act(() => setParts([widget("v1", "<p>12</p>"), widget("v2", "<p>13</p>")]))
  expect(frame()?.srcdoc).toContain("<p>13</p>")

  await goBack(() => window.history.back())
  expect(frame()).toBeNull()
  expect((screen.getByLabelText("Message") as HTMLTextAreaElement).value).toBe("half a thought")
})

it("opens a file and its own Back button takes the address back", async () => {
  setParts([file])
  render(<Session parts={[file]} />)
  press(/Report/)
  expect(await screen.findByText("shows /git/repo/report.md")).toBeTruthy()
  await goBack(() => fireEvent.click(screen.getByRole("button", { name: "Back to the chat" })))
  expect(window.location.search).toBe("?id=t1")
  expect(screen.queryByRole("dialog")).toBeNull()
})

it("keeps the view over a reload and closes it without leaving the thread", () => {
  window.history.replaceState(null, "", "/m/thread?id=t1&show=widget%3Aw1")
  setParts([widget("v1", "<p>12</p>")])
  render(<Session parts={[]} />)
  expect(frame()).not.toBeNull()
  press("Back to the chat")
  expect(window.location.search).toBe("?id=t1")
  expect(frame()).toBeNull()
})

it("starts the app preview when it is opened, not before", async () => {
  const workspace = { id: "w", title: "Work", repo: "/git/repo", branch: "work", target: "master", path: "/w", state: "open", behind: 0, conflict: null, last_land: null, review: null, review_rounds: [], follow_up: null }
  const answer = (state: string) => ({ workspace, preview: { state, url: "http://preview.test/app", agent_url: null, error: null, app: false } }) as unknown as ThreadWorkspaceState
  api.readThreadWorkspace.mockResolvedValue(answer("stopped"))
  api.selectThreadPreview.mockResolvedValue(answer("ready"))
  setParts([])
  render(<Session parts={[]} />)
  expect(api.selectThreadPreview).not.toHaveBeenCalled()
  press("App")
  expect((await screen.findByTitle("Workspace preview")).getAttribute("src")).toBe("http://preview.test/app")
  expect(api.selectThreadPreview).toHaveBeenCalledWith("t1")
})

it("shows factory notices as one row that opens to each notice, without the agent's commands", () => {
  const text = "factory: wave a was merged  id 11111111  merged  2/2 done  $1.50\n  next: waves.remove\n\nfactory: task b is blocked  id 22222222  blocked\n  why: gates failed"
  render(<TranscriptItemView item={{ kind: "contextInjected", itemId: "n1", text, summary: text, outcome: "info", source: { kind: "toolServer", server: "factory" } }} />)
  expect(screen.queryByText("gates failed")).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "2 factory updates · task b is blocked" }))
  expect(screen.getByText("wave a was merged")).toBeTruthy()
  expect(screen.getByText("gates failed")).toBeTruthy()
  expect(screen.queryByText(/waves\.remove/)).toBeNull()
})

it("draws a plot from its thread instead of showing its script", async () => {
  const plot = part("p1", "show_plot", { title: "Sine", script: "print(fig.to_json())" })
  render(<TranscriptThreadContext value="t1"><TranscriptItemView item={{ ...plot, kind: "uiPart", itemId: "p1" }} /></TranscriptThreadContext>)
  await screen.findByText("draws Sine")
  expect(fetchThreadPlot).toHaveBeenCalledWith("t1", "p1")
  expect(screen.queryByText(/to_json/)).toBeNull()
})
