// A workspace thread's Preview panel and "open as app" (`useThreadPreview.tsx`) over a faked thread workspace API.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { openWorkspace } from "@/__tests__/threadFixtures"
import type { ThreadWorkspaceState, WorkspacePreview } from "@/lib/domain/threads"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), selectThreadPreview: vi.fn(), keepThreadPreview: vi.fn(), stopThreadPreview: vi.fn() }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { FilePanelProvider, FilePanelSlot, FilePanelToggle } from "@/features/editor/FilePanel"
import { threadWorkspaceResource, type BrowserPageCopy } from "@/lib/client"
import { useThreadPreview } from "../useThreadPreview"
import { KEEP_ALIVE_MS } from "@/features/threads/useWorkspacePreview"

const PREVIEW_URL = "http://preview.test/app"

const OPEN_WORKSPACE = openWorkspace()

function preview(overrides: Partial<WorkspacePreview> = {}): WorkspacePreview {
  return { state: "ready", url: PREVIEW_URL, agent_url: "http://127.0.0.1:8150", error: null, app: false, copies_data: false, ...overrides }
}

// The shared workspace resource caches per thread across tests, so each test reads a thread of its own
let threadCount = 0
let threadId = ""
/** The page the agent's browser shows. */
let agentPage = "about:blank"
const onPicked = vi.fn()
const readPage = vi.fn<() => Promise<BrowserPageCopy | null>>()

function answer(state: ThreadWorkspaceState) {
  api.readThreadWorkspace.mockResolvedValue(state)
  api.selectThreadPreview.mockResolvedValue(state)
  api.keepThreadPreview.mockResolvedValue(state)
}

function ThreadPreviewHarness({ id }: { id: string }) {
  const { panel, button, pageButton } = useThreadPreview(id, onPicked)
  return <>{button}{pageButton(agentPage, readPage)}{panel}</>
}

function tabValue(isActive: boolean): TabContextValue {
  return { tab: { id: "tab-1" }, isActive } as TabContextValue
}

function threadTab(isActive: boolean) {
  return (
    <TabContext.Provider value={tabValue(isActive)}>
      <FilePanelProvider>
        <ThreadPreviewHarness id={threadId} />
        <FilePanelToggle />
        <FilePanelSlot />
      </FilePanelProvider>
    </TabContext.Provider>
  )
}

/** Open the empty side panel and give its Preview button. */
async function previewButton() {
  fireEvent.click(await screen.findByRole("button", { name: "Open file panel" }))
  return screen.getByRole("tab", { name: "Preview" })
}

const renderThreadTab = (isActive = true) => render(threadTab(isActive))

beforeEach(() => {
  threadCount += 1
  threadId = `thread-${threadCount}`
  agentPage = "about:blank"
  readPage.mockResolvedValue(null)
})

afterEach(() => { vi.clearAllMocks() })

it("starts the preview of a session whose worktree was released", async () => {
  answer({ workspace: { ...OPEN_WORKSPACE, state: "released", path: null }, preview: preview({ state: "stopped", url: null, agent_url: "" }) })
  api.selectThreadPreview.mockResolvedValue({ workspace: { ...OPEN_WORKSPACE, id: "fresh" }, preview: preview() })
  renderThreadTab()

  fireEvent.click(await previewButton())

  expect(await screen.findByTitle("Workspace preview")).toBeInTheDocument()
})

describe("useThreadPreview", () => {
  it.each(["http://127.0.0.1:8150", "http://localhost:8150"])("opens the page the agent has open at %s, again on each click", async (origin) => {
    agentPage = `${origin}/app/notes?id=3#end`
    answer({ workspace: OPEN_WORKSPACE, preview: preview() })
    renderThreadTab()
    const open = await screen.findByRole("button", { name: "Open this page" })
    fireEvent.click(open)
    await waitFor(() => expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", "http://preview.test/app/notes?id=3#end"))
    const frame = screen.getByTitle("Workspace preview")
    await waitFor(() => expect(open).toBeEnabled())
    fireEvent.click(open)
    await waitFor(() => expect(screen.getByTitle("Workspace preview")).not.toBe(frame))
  })

  it("opens a copy of the agent's page: the gate's copy page gets its state once, and only that page", async () => {
    agentPage = "http://127.0.0.1:8150/app/notes"
    readPage.mockResolvedValue({ url: agentPage, session: { "gigachad:tabs": "[1]" } })
    answer({ workspace: OPEN_WORKSPACE, preview: preview() })
    renderThreadTab()
    fireEvent.click(await screen.findByRole("button", { name: "Open this page" }))
    await waitFor(() => expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", "http://preview.test/preview-copy"))
    const source = screen.getByTitle<HTMLIFrameElement>("Workspace preview").contentWindow!
    const post = vi.spyOn(source, "postMessage").mockImplementation(() => {})
    const ready = (origin: string) => window.dispatchEvent(new MessageEvent("message", { source, origin, data: { type: "gigachad.preview-copy-ready" } }))
    ready("http://evil.test")
    expect(post).not.toHaveBeenCalled()
    ready("http://preview.test")
    const copy = { type: "gigachad.preview-copy", url: "http://preview.test/app/notes", session: { "gigachad:tabs": "[1]" } }
    expect(post).toHaveBeenCalledExactlyOnceWith(copy, "http://preview.test")
    // A reload keeps what the user did since
    fireEvent.click(screen.getByRole("button", { name: /reload/i }))
    expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", "http://preview.test/app/notes")
  })

  it("opens the address alone when the gate's copy page does not answer", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      agentPage = "http://127.0.0.1:8150/app/notes"
      readPage.mockResolvedValue({ url: agentPage, session: { "gigachad:tabs": "[1]" } })
      answer({ workspace: OPEN_WORKSPACE, preview: preview() })
      renderThreadTab()
      fireEvent.click(await screen.findByRole("button", { name: "Open this page" }))
      await waitFor(() => expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", "http://preview.test/preview-copy"))
      act(() => vi.advanceTimersByTime(5_000))
      expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", "http://preview.test/app/notes")
    } finally {
      vi.useRealTimers()
    }
  })

  it("opens the agent's page of a preview whose own address says localhost", async () => {
    agentPage = "http://127.0.0.1:8150/app/notes"
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ agent_url: "http://localhost:8150" }) })
    renderThreadTab()
    expect(await screen.findByRole("button", { name: "Open this page" })).toBeInTheDocument()
  })

  it("keeps the page opened right after closing when the stop answers late", async () => {
    agentPage = "http://127.0.0.1:8150/app/notes"
    const running = { workspace: OPEN_WORKSPACE, preview: preview() }
    answer(running)
    const { promise: stopAnswer, resolve: answerStop } = Promise.withResolvers<ThreadWorkspaceState>()
    api.stopThreadPreview.mockReturnValue(stopAnswer)
    renderThreadTab()
    await screen.findByTitle("Workspace preview")
    fireEvent.click(screen.getByRole("button", { name: "Close Preview" }))
    expect(screen.queryByTitle("Workspace preview")).not.toBeInTheDocument()
    const openPage = screen.getByRole("button", { name: "Open this page" })
    await act(async () => { fireEvent.click(openPage) })
    await act(async () => answerStop(running))
    await waitFor(() => expect(openPage).toBeEnabled())
    expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", "http://preview.test/app/notes")
  })

  it("shows a closed preview again when the agent starts it after it stopped", async () => {
    const running = { workspace: OPEN_WORKSPACE, preview: preview() }
    answer(running)
    api.stopThreadPreview.mockResolvedValue(running)
    renderThreadTab()
    await screen.findByTitle("Workspace preview")
    fireEvent.click(screen.getByRole("button", { name: "Close Preview" }))
    await waitFor(() => expect(screen.queryByTitle("Workspace preview")).not.toBeInTheDocument())
    act(() => threadWorkspaceResource(threadId).set({ workspace: OPEN_WORKSPACE, preview: preview({ state: "stopped", url: null }) }))
    act(() => threadWorkspaceResource(threadId).set(running))
    expect(await screen.findByTitle("Workspace preview")).toBeInTheDocument()
  })

  const FRESH_WORKSPACE = { workspace: { ...OPEN_WORKSPACE, id: "workspace-2" }, preview: preview({ url: "http://preview.test/fresh" }) }

  it("forgets the opened page when the thread goes on in a fresh workspace", async () => {
    agentPage = "http://127.0.0.1:8150/app/notes"
    answer({ workspace: OPEN_WORKSPACE, preview: preview() })
    renderThreadTab()
    const openPage = await screen.findByRole("button", { name: "Open this page" })
    await act(async () => { fireEvent.click(openPage) })
    await waitFor(() => expect(openPage).toBeEnabled())
    expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", "http://preview.test/app/notes")
    act(() => threadWorkspaceResource(threadId).set(FRESH_WORKSPACE))
    expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", "http://preview.test/fresh")
  })

  it("opens at the start page again after the preview stopped by itself", async () => {
    agentPage = "http://127.0.0.1:8150/app/notes"
    const running = { workspace: OPEN_WORKSPACE, preview: preview() }
    answer(running)
    renderThreadTab()
    const openPage = await screen.findByRole("button", { name: "Open this page" })
    await act(async () => { fireEvent.click(openPage) })
    await waitFor(() => expect(openPage).toBeEnabled())
    expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", "http://preview.test/app/notes")
    act(() => threadWorkspaceResource(threadId).set({ workspace: OPEN_WORKSPACE, preview: preview({ state: "stopped", url: null }) }))
    act(() => threadWorkspaceResource(threadId).set(running))
    expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", PREVIEW_URL)
  })

  it("shows a fresh workspace's preview although the earlier one was closed", async () => {
    const running = { workspace: OPEN_WORKSPACE, preview: preview() }
    answer(running)
    api.stopThreadPreview.mockResolvedValue(running)
    renderThreadTab()
    await screen.findByTitle("Workspace preview")
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Close Preview" })) })
    expect(screen.queryByTitle("Workspace preview")).not.toBeInTheDocument()
    act(() => threadWorkspaceResource(threadId).set(FRESH_WORKSPACE))
    expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", "http://preview.test/fresh")
  })

  it("offers no page of another site", async () => {
    agentPage = "https://example.com/app"
    answer({ workspace: OPEN_WORKSPACE, preview: preview() })
    renderThreadTab()
    await screen.findByTitle("Workspace preview")
    expect(screen.queryByRole("button", { name: "Open this page" })).not.toBeInTheDocument()
  })

  it("closes for the user while the preview runs on for the agent, and opens again", async () => {
    const running = { workspace: OPEN_WORKSPACE, preview: preview() }
    answer(running)
    api.stopThreadPreview.mockResolvedValue(running)
    renderThreadTab()
    await screen.findByTitle("Workspace preview")
    fireEvent.click(screen.getByRole("button", { name: "Close Preview" }))
    await waitFor(() => expect(screen.queryByTitle("Workspace preview")).not.toBeInTheDocument())
    fireEvent.click(screen.getByRole("button", { name: "Open preview" }))
    expect(await screen.findByTitle("Workspace preview")).toBeInTheDocument()
  })

  it.each([
    ["a thread without a workspace", { workspace: null, preview: null }],
    ["a repo without a preview", { workspace: OPEN_WORKSPACE, preview: null }],
    ["an ended workspace", { workspace: { ...OPEN_WORKSPACE, state: "landed" as const }, preview: preview() }],
  ])("shows no panel for %s", async (_case, state: ThreadWorkspaceState) => {
    answer(state)
    renderThreadTab()
    await waitFor(() => expect(api.readThreadWorkspace).toHaveBeenCalled())
    await Promise.resolve()
    expect(screen.queryByRole("tab", { name: "Preview", hidden: true })).not.toBeInTheDocument()
    expect(screen.queryByTitle("Workspace preview")).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Open preview" })).not.toBeInTheDocument()
  })

  it("never starts a stopped preview when the tab comes to the front, and shows no panel for it", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ state: "stopped", url: null }) })
    const view = renderThreadTab(false)
    view.rerender(threadTab(true))
    await previewButton()
    expect(api.selectThreadPreview).not.toHaveBeenCalled()
    expect(screen.queryByRole("status")).not.toBeInTheDocument()
  })

  it("opens on the user's click, stops when its tab is closed and stays closed until the next click", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ state: "stopped", url: null }) })
    const view = renderThreadTab()
    api.selectThreadPreview.mockResolvedValue({ workspace: OPEN_WORKSPACE, preview: preview() })
    api.stopThreadPreview.mockResolvedValue({ workspace: OPEN_WORKSPACE, preview: preview({ state: "stopped", url: null }) })
    fireEvent.click(await previewButton())
    await screen.findByTitle("Workspace preview")
    expect(screen.getByRole("tab", { name: "Preview" })).toHaveAttribute("aria-selected", "true")
    fireEvent.click(screen.getByRole("tab", { name: "Preview" }))

    fireEvent.click(screen.getByRole("button", { name: "Close Preview" }))
    await waitFor(() => expect(screen.getByRole("tab", { name: "Preview" })).toHaveAttribute("aria-selected", "false"))
    expect(api.stopThreadPreview).toHaveBeenCalledWith(threadId)
    view.rerender(threadTab(false))
    view.rerender(threadTab(true))
    await Promise.resolve()
    expect(screen.queryByTitle("Workspace preview")).not.toBeInTheDocument()
    expect(api.selectThreadPreview).toHaveBeenCalledTimes(1)
  })

  it("opens in one click from the composer row, and comes back after the panel was collapsed", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ state: "stopped", url: null }) })
    renderThreadTab()
    api.selectThreadPreview.mockResolvedValue({ workspace: OPEN_WORKSPACE, preview: preview() })
    fireEvent.click(await screen.findByRole("button", { name: "Open preview" }))
    await screen.findByTitle("Workspace preview")
    expect(screen.getByRole("tab", { name: "Preview" })).toHaveAttribute("aria-selected", "true")

    fireEvent.click(screen.getByRole("button", { name: "Close file panel" }))
    expect(await screen.findByRole("button", { name: "Open file panel" })).toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole("button", { name: "Open preview" })).toBeEnabled())
    fireEvent.click(screen.getByRole("button", { name: "Open preview" }))
    expect(await screen.findByRole("button", { name: "Close file panel" })).toBeInTheDocument()
    expect(screen.getByRole("tab", { name: "Preview" })).toHaveAttribute("aria-selected", "true")
  })

  it("opens with its key and hides with it again, which stops nothing", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ state: "stopped", url: null }) })
    renderThreadTab()
    api.selectThreadPreview.mockResolvedValue({ workspace: OPEN_WORKSPACE, preview: preview() })
    await screen.findByRole("button", { name: "Open preview" })
    fireEvent.keyDown(document.body, { key: "p" })
    const frame = await screen.findByTitle("Workspace preview")

    fireEvent.keyDown(document.body, { key: "p" })
    expect(await screen.findByRole("button", { name: "Open file panel" })).toBeInTheDocument()
    fireEvent.keyDown(document.body, { key: "p" })
    expect(await screen.findByRole("button", { name: "Close file panel" })).toBeInTheDocument()
    expect(screen.getByTitle("Workspace preview")).toBe(frame)
    expect(api.stopThreadPreview).not.toHaveBeenCalled()
    expect(api.selectThreadPreview).toHaveBeenCalledTimes(1)
  })

  it("shows why the preview could not be opened", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ state: "stopped", url: null }) })
    renderThreadTab()
    api.selectThreadPreview.mockRejectedValue(new Error("No free preview port"))
    fireEvent.click(await previewButton())
    expect(await screen.findByText("No free preview port")).toBeInTheDocument()
  })

  it.each([
    ["ready", true, 1],
    ["ready", false, 0],
    ["failed", true, 0],
  ] as const)("keeps a %s preview while its tab is in view (%s)", async (state, isActive, keeps) => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      answer({ workspace: OPEN_WORKSPACE, preview: preview({ state }) })
      renderThreadTab(isActive)
      await screen.findByText(state === "failed" ? "The preview failed" : PREVIEW_URL)
      await vi.advanceTimersByTimeAsync(KEEP_ALIVE_MS + 1_000)
      expect(api.keepThreadPreview).toHaveBeenCalledTimes(keeps)
      expect(api.selectThreadPreview).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it.each([
    ["starting", preview({ state: "starting", url: null, error: "crashed: exit 1" }), "Starting the preview"],
    ["failed", preview({ state: "failed", url: null, error: "npm ERR! missing script" }), "The preview failed"],
  ])("says that the preview is %s, with its error", async (_state, shown, status) => {
    answer({ workspace: OPEN_WORKSPACE, preview: shown })
    renderThreadTab()
    expect(await screen.findByText(status)).toBeInTheDocument()
    expect(screen.queryByTitle("Workspace preview")).not.toBeInTheDocument()
    if (shown.error) expect(screen.getByLabelText("Preview error")).toHaveTextContent(shown.error)
  })

  it("reloads the framed preview from the panel's bar", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview() })
    renderThreadTab()
    const frame = await screen.findByTitle("Workspace preview")

    fireEvent.click(screen.getByRole("button", { name: "Reload the preview" }))

    const reloaded = screen.getByTitle("Workspace preview")
    expect(reloaded).not.toBe(frame)
    expect(reloaded).toHaveAttribute("src", PREVIEW_URL)
  })

  it("starts a failed preview again from the panel", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ state: "failed", url: null, error: "exit 1" }) })
    renderThreadTab()
    api.selectThreadPreview.mockResolvedValue({ workspace: OPEN_WORKSPACE, preview: preview({ state: "starting", url: null }) })
    fireEvent.click(await screen.findByRole("button", { name: "Start preview" }))
    expect(await screen.findByText("Starting the preview")).toBeInTheDocument()
    expect(api.selectThreadPreview).toHaveBeenCalledTimes(1)
  })

  it("shows the error of a crash after the preview restarted", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ error: "Segmentation fault" }) })
    renderThreadTab()
    await screen.findByTitle("Workspace preview")
    expect(screen.getByLabelText("Preview error")).toHaveTextContent("Segmentation fault")
  })

  it.each([
    ["ready", { state: "ready" }],
    ["failed", { state: "failed", url: null, error: "exit 1" }],
  ] as const)("offers no fresh data for a %s preview that copies none", async (_state, shown) => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview(shown) })
    renderThreadTab()
    await screen.findByText(shown.state === "ready" ? PREVIEW_URL : "The preview failed")
    expect(screen.queryByRole("button", { name: /fresh/ })).not.toBeInTheDocument()
  })

  it.each([
    ["ready", { state: "ready" }],
    ["failed", { state: "failed", url: null, error: "exit 1" }],
  ] as const)("replaces the data of a %s preview only once confirmed, and reads as starting meanwhile", async (_state, shown) => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ ...shown, copies_data: true }) })
    const { promise: selection, resolve: answerSelection } = Promise.withResolvers<ThreadWorkspaceState>()
    api.selectThreadPreview.mockReturnValue(selection)
    renderThreadTab()
    const replace = await screen.findByRole("button", { name: /fresh/ })

    fireEvent.click(replace)
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument())
    expect(api.selectThreadPreview).not.toHaveBeenCalled()

    fireEvent.click(replace)
    fireEvent.click(screen.getByRole("button", { name: "Replace data" }))
    expect(api.selectThreadPreview).toHaveBeenCalledExactlyOnceWith(threadId, true)
    expect(screen.getByText("Starting the preview")).toBeInTheDocument()
    expect(screen.queryByTitle("Workspace preview")).not.toBeInTheDocument()

    await act(async () => answerSelection({ workspace: OPEN_WORKSPACE, preview: preview({ copies_data: true }) }))
    expect(screen.getByTitle("Workspace preview")).toBeInTheDocument()
  })

  it("says why the data of a running preview could not be replaced", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ copies_data: true }) })
    api.selectThreadPreview.mockRejectedValue(new Error("No free preview port"))
    renderThreadTab()
    fireEvent.click(await screen.findByRole("button", { name: /fresh/ }))
    fireEvent.click(screen.getByRole("button", { name: "Replace data" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("No free preview port")
  })

  it.each([
    ["ready", { state: "ready" }],
    ["failed", { state: "failed", url: null }],
  ] as const)("shows the notice about replaced data in a %s preview apart from its error", async (_state, shown) => {
    const notice = "The data was replaced because its schema changed"
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ ...shown, error: "Segmentation fault", data_notice: notice }) })
    renderThreadTab()
    expect(await screen.findByText(notice)).toBeInTheDocument()
    expect(screen.getByLabelText("Preview error")).toHaveTextContent(/^Segmentation fault$/)
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it("ends pointing at an element with an Escape pressed in the app", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview() })
    renderThreadTab()
    const post = vi.spyOn((await screen.findByTitle<HTMLIFrameElement>("Workspace preview")).contentWindow!, "postMessage").mockImplementation(() => {})
    fireEvent.click(screen.getByRole("button", { name: "Point at an element for the agent" }))
    expect(post).toHaveBeenLastCalledWith({ type: "gigachad.pick-start" }, "http://preview.test")

    fireEvent.keyDown(document.body, { key: "Escape" })

    expect(post).toHaveBeenLastCalledWith({ type: "gigachad.pick-stop" }, "http://preview.test")
  })

  it("offers open as app only when the preview is an app", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ app: false }) })
    renderThreadTab()
    await screen.findByTitle("Workspace preview")
    expect(screen.queryByRole("button", { name: "Open as app" })).not.toBeInTheDocument()
  })

  it("opens the preview as the app over the whole window and returns to the app on its control", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ app: true }) })
    renderThreadTab()
    fireEvent.click(await screen.findByRole("button", { name: "Open as app" }))

    const appView = screen.getByRole("dialog", { name: "Preview as app" })
    expect(appView.parentElement).toBe(document.body)
    expect(screen.getAllByTitle("Workspace preview")).toHaveLength(1)
    expect(appView.querySelector("iframe")).toHaveAttribute("src", PREVIEW_URL)

    fireEvent.click(screen.getByRole("button", { name: "Back to gigachad" }))
    expect(screen.queryByRole("dialog", { name: "Preview as app" })).not.toBeInTheDocument()
    expect(screen.getByTitle("Workspace preview")).toHaveAttribute("src", PREVIEW_URL)
  })
})
