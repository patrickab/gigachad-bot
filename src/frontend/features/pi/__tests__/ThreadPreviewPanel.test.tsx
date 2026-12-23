// A workspace thread's Preview panel and "open as app" (`useThreadPreview.tsx`) over a faked thread workspace API.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { ThreadWorkspaceState, WorkspacePreview } from "@/lib/domain/threads"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), selectThreadPreview: vi.fn() }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { KEEP_ALIVE_MS, useThreadPreview } from "../useThreadPreview"

const PREVIEW_URL = "http://preview.test/app"

const OPEN_WORKSPACE: NonNullable<ThreadWorkspaceState["workspace"]> = {
  id: "workspace-1", title: "Work", repo: "/git/repo", branch: "work", target: "master", path: "/git/worktrees/repo/work",
  state: "open", behind: 0, conflict: null, last_land: null, review: null, follow_up: null,
}

function preview(overrides: Partial<WorkspacePreview> = {}): WorkspacePreview {
  return { state: "ready", url: PREVIEW_URL, agent_url: "http://127.0.0.1:8150", error: null, app: false, ...overrides }
}

// The shared workspace resource caches per thread across tests, so each test reads a thread of its own
let threadCount = 0
let threadId = ""

function answer(state: ThreadWorkspaceState) {
  api.readThreadWorkspace.mockResolvedValue(state)
  api.selectThreadPreview.mockResolvedValue(state)
}

function ThreadPreviewHarness({ id }: { id: string }) {
  return <>{useThreadPreview(id).panel}</>
}

function tabValue(isActive: boolean): TabContextValue {
  return { tab: { id: "tab-1" }, isActive } as TabContextValue
}

function threadTab(isActive: boolean) {
  return (
    <TabContext.Provider value={tabValue(isActive)}>
      <FilePanelProvider>
        <ThreadPreviewHarness id={threadId} />
        <FilePanelSlot />
      </FilePanelProvider>
    </TabContext.Provider>
  )
}

const renderThreadTab = (isActive = true) => render(threadTab(isActive))

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
  threadCount += 1
  threadId = `thread-${threadCount}`
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  vi.unstubAllGlobals()
})

describe("useThreadPreview", () => {
  it.each([
    ["a thread without a workspace", { workspace: null, preview: null }],
    ["a repo without a preview", { workspace: OPEN_WORKSPACE, preview: null }],
    ["an ended workspace", { workspace: { ...OPEN_WORKSPACE, state: "landed" as const }, preview: preview() }],
  ])("shows no panel for %s", async (_case, state: ThreadWorkspaceState) => {
    answer(state)
    renderThreadTab()
    await waitFor(() => expect(api.readThreadWorkspace).toHaveBeenCalled())
    await Promise.resolve()
    expect(screen.queryByRole("tab", { name: /Preview/ })).not.toBeInTheDocument()
    expect(screen.queryByTitle("Workspace preview")).not.toBeInTheDocument()
  })

  it("selects the preview once per activation of the tab, never while it is in the background", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview() })
    const view = renderThreadTab(false)
    await screen.findByTitle("Workspace preview")
    expect(api.selectThreadPreview).not.toHaveBeenCalled()

    view.rerender(threadTab(true))
    await waitFor(() => expect(api.selectThreadPreview).toHaveBeenCalledTimes(1))
    view.rerender(threadTab(true))
    view.rerender(threadTab(false))
    view.rerender(threadTab(true))
    await waitFor(() => expect(api.selectThreadPreview).toHaveBeenCalledTimes(2))
    expect(api.selectThreadPreview).toHaveBeenCalledWith(threadId)
  })

  it.each([
    ["ready", true, 2],
    ["ready", false, 0],
    ["failed", true, 1],
  ] as const)("keeps a %s preview selected while its tab is in view (%s)", async (state, isActive, selections) => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      answer({ workspace: OPEN_WORKSPACE, preview: preview({ state }) })
      renderThreadTab(isActive)
      await screen.findByRole("tab", { name: /Preview/ })
      await vi.advanceTimersByTimeAsync(KEEP_ALIVE_MS + 1_000)
      expect(api.selectThreadPreview).toHaveBeenCalledTimes(selections)
    } finally {
      vi.useRealTimers()
    }
  })

  it("frames the preview's url once it is ready", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview() })
    renderThreadTab()
    expect(await screen.findByTitle("Workspace preview")).toHaveAttribute("src", PREVIEW_URL)
  })

  it.each([
    ["starting", preview({ state: "starting", url: null, error: "crashed: exit 1" }), "Starting the preview"],
    ["stopped", preview({ state: "stopped", url: null }), "The preview is stopped"],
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

  it("starts a stopped preview again from the panel", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ state: "stopped", url: null }) })
    renderThreadTab()
    await waitFor(() => expect(api.selectThreadPreview).toHaveBeenCalledTimes(1))
    api.selectThreadPreview.mockResolvedValue({ workspace: OPEN_WORKSPACE, preview: preview({ state: "starting", url: null }) })
    fireEvent.click(await screen.findByRole("button", { name: "Start preview" }))
    expect(await screen.findByText("Starting the preview")).toBeInTheDocument()
    expect(api.selectThreadPreview).toHaveBeenCalledTimes(2)
  })

  it("shows the error of a crash after the preview restarted", async () => {
    answer({ workspace: OPEN_WORKSPACE, preview: preview({ error: "Segmentation fault" }) })
    renderThreadTab()
    await screen.findByTitle("Workspace preview")
    expect(screen.getByLabelText("Preview error")).toHaveTextContent("Segmentation fault")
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
