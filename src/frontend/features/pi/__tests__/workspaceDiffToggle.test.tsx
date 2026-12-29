// The key `d` of a thread's workspace in the real file panel: it opens the diff, and pressed again it leaves the panel as it was.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { FileText } from "lucide-react"
import { FilePanelProvider, FilePanelSlot, FilePanelToggle, PinnedPanel, usePanelTabShown } from "@/features/editor/FilePanel"
import type { ThreadWorkspace } from "@/lib/domain/threads"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), readThreadWorkspaceDiff: vi.fn() }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/features/editor/diff/DiffSurface", () => ({ DiffSurface: () => <p>the diff</p> }))
vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: () => false }))

import { useThreadWorkspace } from "../useThreadWorkspace"

const OPEN: ThreadWorkspace = {
  id: "w1", title: "Session", repo: "/w/repo", branch: "ws/session", target: "master", path: "/w/worktrees/repo/1",
  state: "open", behind: 0, conflict: null, last_land: null, review: null, review_rounds: [], follow_up: null, has_uncommitted_changes: false, has_unmerged_work: true,
}

function Session({ threadId, tabs }: { threadId: string; tabs: string[] }) {
  const { controls, panel } = useThreadWorkspace(threadId)
  const shown = { plan: usePanelTabShown("plan"), notes: usePanelTabShown("notes"), diff: usePanelTabShown("workspace-diff") }
  return <>
    {controls}{panel}<FilePanelToggle />
    {tabs.map((id, order) => <PinnedPanel key={id} id={id} label={id} icon={FileText} place={(["browser", "preview"] as const)[order]}>{id}</PinnedPanel>)}
    <output>{Object.entries(shown).filter(([, isShown]) => isShown).map(([id]) => id).join() || "none"}</output>
  </>
}

async function openSession(threadId: string, tabs: string[]) {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} unobserve() {} })
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {}, removeItem: () => {} })
  api.readThreadWorkspace.mockResolvedValue({ workspace: OPEN, preview: null })
  api.readThreadWorkspaceDiff.mockResolvedValue({ base: "abc", diff: "", files: [] })
  render(<FilePanelProvider><main><Session threadId={threadId} tabs={tabs} /></main><FilePanelSlot /></FilePanelProvider>)
  await screen.findByRole("button", { name: /^Workspace ws\/session/ })
}

const shownTab = () => screen.getByRole("status").textContent
const pressDiffKey = () => fireEvent.keyDown(document.body, { key: "d" })

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

describe("the diff's key", () => {
  it("leaves an empty panel closed again", async () => {
    await openSession("empty", [])
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("diff"))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("none"))
    expect(screen.queryByText("the diff")).toBeNull()
  })

  it("brings back the tab that was in front", async () => {
    await openSession("tabs", ["plan", "notes"])
    fireEvent.click(screen.getByRole("tab", { name: /notes/ }))
    expect(shownTab()).toBe("notes")
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("diff"))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("notes"))
  })

  it("collapses a panel that was collapsed", async () => {
    await openSession("collapsed", ["plan"])
    fireEvent.click(screen.getAllByRole("button", { name: /file panel/i })[0])
    await waitFor(() => expect(shownTab()).toBe("none"))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("diff"))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("none"))
  })

  it("brings a diff behind another tab to the front instead of closing it", async () => {
    await openSession("behind", ["plan"])
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("diff"))
    fireEvent.click(screen.getByRole("tab", { name: /plan/ }))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("diff"))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("plan"))
  })
})
