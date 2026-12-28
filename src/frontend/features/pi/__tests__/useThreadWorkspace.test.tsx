// Tests of a thread's workspace Diff tab (useThreadWorkspace) with the API, the file panel and the diff view faked:
// opening and Reload read the diff again, review comments go to the thread (`steer` while it runs, else `prompt`) and are then
// cleared, and the tab hides once the workspace ended. Also the poll (`watchThreadWorkspace`): fast while a follow-up is pending, and
// none for a thread in an app tab behind another one, which is read at once when its tab comes to the front.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { useReviewNotes, type ReviewNote } from "@/features/editor/diff/review"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { threadWorkspaceResource, watchThreadWorkspace } from "@/lib/client"
import type { ThreadWorkspace } from "@/lib/domain/threads"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), readThreadWorkspaceDiff: vi.fn(), sendToThread: vi.fn() }))
const fakes = vi.hoisted(() => ({ freePanelFront: vi.fn(), running: false }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/features/editor/FilePanel", () => ({
  usePanelView: (_id: string, show: () => void, unmount: () => void) => {
    const open = () => { fakes.freePanelFront(); show() }
    return { isShown: false, open, close: unmount, toggle: open }
  },
  usePanelTabShown: () => false,
  PinnedPanel: ({ label, children }: { label: string; children: ReactNode }) => <section aria-label={label}>{children}</section>,
}))
vi.mock("@/features/editor/diff/BranchDiff", () => ({ BranchDiff: ({ root, start }: { root: string; start?: { onChange: (start: string) => void } }) => <><p>diff of {root}</p>{start && <button type="button" onClick={() => start.onChange("session")}>Session start</button>}</> }))
vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: () => fakes.running }))
vi.mock("../ThreadWorkspaceControls", () => ({
  ThreadWorkspaceControls: ({ onToggleDiff }: { onToggleDiff: () => void }) => <button type="button" onClick={onToggleDiff}>Diff</button>,
}))

import { useThreadWorkspace } from "../useThreadWorkspace"

const OPEN: ThreadWorkspace = {
  id: "w1", title: "Session", repo: "/w/repo", branch: "ws/session", target: "master", path: "/w/worktrees/repo/1",
  state: "open", behind: 0, conflict: null, last_land: null, review: null, review_rounds: [], follow_up: null, has_uncommitted_changes: false, has_unmerged_work: false,
}

function Harness({ threadId }: { threadId: string }) {
  const { controls, panel } = useThreadWorkspace(threadId)
  return <>{controls}{panel}</>
}

function WorkspaceTitle({ threadId }: { threadId: string }) {
  return <>{useThreadWorkspaceState(threadId).state?.workspace?.title}</>
}

function TabbedWorkspaceTitle({ isActive }: { isActive: boolean }) {
  return (
    <TabContext.Provider value={{ tab: { id: "tab-1" }, isActive } as TabContextValue}>
      <WorkspaceTitle threadId="tabbed" />
    </TabContext.Provider>
  )
}

let threadCount = 0

const NOTE: ReviewNote = { id: "n1", path: "src/a.ts", side: "new", line: 1, lineText: "const one = 1", quote: ["+const one = 1"], comment: "rename one" }

/** Keep `notes` as the pending review of thread `threadId`, as an earlier visit left them. */
function storeNotes(threadId: string, notes: ReviewNote[]) {
  const hook = renderHook(() => useReviewNotes(`workspace-diff:${threadId}`))
  act(() => hook.result.current.update(() => notes))
  hook.unmount()
}

/** Render a fresh thread whose workspace reads as `workspace`, and open its Diff tab. */
async function openDiffTab(workspace: ThreadWorkspace, notes: ReviewNote[] = []) {
  threadCount += 1
  const threadId = `t${threadCount}`
  storeNotes(threadId, notes)
  api.readThreadWorkspace.mockResolvedValue({ workspace, preview: null })
  api.readThreadWorkspaceDiff.mockResolvedValue({ base: "abc", diff: "", files: [] })
  render(<Harness threadId={threadId} />)
  expect(screen.queryByRole("region", { name: "Diff" })).toBeNull()
  fakes.freePanelFront.mockClear()
  fireEvent.click(screen.getByRole("button", { name: "Diff" }))
  expect(fakes.freePanelFront).toHaveBeenCalledOnce()
  await screen.findByRole("region", { name: "Diff" })
  return threadId
}

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
  cleanup()
  vi.useRealTimers()
  vi.clearAllMocks()
  fakes.running = false
})

describe("useThreadWorkspace", () => {
  it("shows the branch's diff in the tab once the diff view has loaded", async () => {
    await openDiffTab(OPEN)
    expect(await screen.findByText("diff of ws/session")).toBeInTheDocument()
  })

  it("offers the session start only where the workspace recorded it", async () => {
    await openDiffTab(OPEN)
    await screen.findByText("diff of ws/session")
    expect(screen.queryByRole("button", { name: "Session start" })).toBeNull()
    cleanup()

    const threadId = await openDiffTab({ ...OPEN, start_commit: "abc" })
    fireEvent.click(await screen.findByRole("button", { name: "Session start" }))
    await waitFor(() => expect(api.readThreadWorkspaceDiff).toHaveBeenLastCalledWith(threadId, "session"))
  })

  it("reads the diff again on Reload", async () => {
    await openDiffTab(OPEN)
    await vi.waitFor(() => expect(api.readThreadWorkspaceDiff).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByRole("button", { name: "Reload the diff" }))
    await vi.waitFor(() => expect(api.readThreadWorkspaceDiff).toHaveBeenCalledTimes(2))
  })

  it.each([
    { running: true, mode: "steer" },
    { running: false, mode: "prompt" },
  ])("sends review comments as $mode when running is $running and clears them", async ({ running, mode }) => {
    fakes.running = running
    const threadId = await openDiffTab(OPEN, [NOTE])
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: /Send review/ })) })
    expect(api.sendToThread).toHaveBeenCalledWith(threadId, expect.stringContaining("rename one"), [], mode)
    expect(screen.queryByRole("button", { name: /Send review/ })).toBeNull()
  })

  it("polls a workspace with a pending follow-up at the fast pace", async () => {
    vi.useFakeTimers()
    const pending: ThreadWorkspace = { ...OPEN, follow_up: { kind: "merge", attempt: null, waits_for: [] } }
    api.readThreadWorkspace.mockResolvedValue({ workspace: pending, preview: null })
    threadWorkspaceResource("polled").set({ workspace: pending, preview: null })
    const unwatch = watchThreadWorkspace("polled")
    await vi.advanceTimersByTimeAsync(0)
    api.readThreadWorkspace.mockClear() // the read a starting watch begins with
    await vi.advanceTimersByTimeAsync(2_000)
    unwatch()
    expect(api.readThreadWorkspace).toHaveBeenCalled()
  })

  it("reads again after a failed first read, and then at the pace of the answer", async () => {
    vi.useFakeTimers()
    const landing = { workspace: { ...OPEN, state: "landing" }, preview: null }
    api.readThreadWorkspace.mockRejectedValueOnce(new Error("503")).mockImplementation(async () => structuredClone(landing))
    const unwatch = watchThreadWorkspace("flaky")
    await vi.advanceTimersByTimeAsync(9_000)
    expect(api.readThreadWorkspace).toHaveBeenCalledTimes(1)
    await vi.advanceTimersByTimeAsync(1_000)
    const read = threadWorkspaceResource("flaky").get()
    expect(read).toEqual(landing)
    // Unchanged answers keep the value's identity and the poll goes on
    await vi.advanceTimersByTimeAsync(4_000)
    unwatch()
    expect(api.readThreadWorkspace).toHaveBeenCalledTimes(4)
    expect(threadWorkspaceResource("flaky").get()).toBe(read)
  })

  it("waits for a first read slower than the poll instead of dropping its answer", async () => {
    vi.useFakeTimers()
    api.readThreadWorkspace.mockImplementation(() => new Promise((resolve) => { setTimeout(() => resolve({ workspace: OPEN, preview: null }), 12_000) }))
    const unwatch = watchThreadWorkspace("slow")
    await vi.advanceTimersByTimeAsync(12_000)
    unwatch()
    expect(api.readThreadWorkspace).toHaveBeenCalledTimes(1)
    expect(threadWorkspaceResource("slow").get()?.workspace).toEqual(OPEN)
  })

  it("takes the answers of re-reads slower than the fast pace", async () => {
    vi.useFakeTimers()
    const reviewing: ThreadWorkspace = { ...OPEN, state: "reviewing" }
    api.readThreadWorkspace.mockResolvedValue({ workspace: reviewing, preview: null })
    const unwatch = watchThreadWorkspace("busy")
    await vi.advanceTimersByTimeAsync(0)
    api.readThreadWorkspace.mockImplementation(() => new Promise((resolve) => { setTimeout(() => resolve({ workspace: OPEN, preview: null }), 5_000) }))
    await vi.advanceTimersByTimeAsync(7_000)
    unwatch()
    expect(threadWorkspaceResource("busy").get()?.workspace).toEqual(OPEN)
  })

  it("gives up a first read that hangs and reads again", async () => {
    vi.useFakeTimers()
    api.readThreadWorkspace.mockImplementationOnce(() => new Promise(() => {})).mockResolvedValue({ workspace: OPEN, preview: null })
    const unwatch = watchThreadWorkspace("hung")
    await vi.advanceTimersByTimeAsync(30_000)
    unwatch()
    expect(threadWorkspaceResource("hung").get()?.workspace).toEqual(OPEN)
  })

  it("reads at once for a second watcher, also of a thread that had no workspace", async () => {
    vi.useFakeTimers()
    api.readThreadWorkspace.mockResolvedValue({ workspace: null, preview: null })
    const unwatchInbox = watchThreadWorkspace("shared")
    await vi.advanceTimersByTimeAsync(60_000)
    expect(api.readThreadWorkspace).toHaveBeenCalledTimes(1)
    api.readThreadWorkspace.mockResolvedValue({ workspace: OPEN, preview: null })
    const unwatchTab = watchThreadWorkspace("shared")
    await vi.advanceTimersByTimeAsync(0)
    expect(threadWorkspaceResource("shared").get()?.workspace).toEqual(OPEN)
    unwatchInbox()
    unwatchTab()
  })

  it("gives a watcher that joins during a read an answer begun after it started watching", async () => {
    vi.useFakeTimers()
    api.readThreadWorkspace
      .mockImplementationOnce(() => new Promise((resolve) => { setTimeout(() => resolve({ workspace: null, preview: null }), 5_000) }))
      .mockResolvedValue({ workspace: OPEN, preview: null })
    const unwatchInbox = watchThreadWorkspace("joined")
    await vi.advanceTimersByTimeAsync(1_000)
    const unwatchTab = watchThreadWorkspace("joined")
    await vi.advanceTimersByTimeAsync(4_000)
    unwatchInbox()
    unwatchTab()
    expect(threadWorkspaceResource("joined").get()?.workspace).toEqual(OPEN)
  })

  it("reads a thread behind another tab only once its tab comes to the front", async () => {
    vi.useFakeTimers()
    api.readThreadWorkspace.mockResolvedValue({ workspace: OPEN, preview: null })
    const { rerender } = render(<TabbedWorkspaceTitle isActive />)
    await act(() => vi.advanceTimersByTimeAsync(10_000))
    expect(api.readThreadWorkspace).toHaveBeenCalledTimes(2) // on mount and by the poll

    rerender(<TabbedWorkspaceTitle isActive={false} />)
    api.readThreadWorkspace.mockClear()
    await act(() => vi.advanceTimersByTimeAsync(60_000))
    expect(api.readThreadWorkspace).not.toHaveBeenCalled()

    rerender(<TabbedWorkspaceTitle isActive />)
    expect(api.readThreadWorkspace).toHaveBeenCalledTimes(1)
    await act(() => vi.advanceTimersByTimeAsync(0))
  })

  it("hides the tab once the workspace ended", async () => {
    const threadId = await openDiffTab(OPEN)
    act(() => threadWorkspaceResource(threadId).set({ workspace: { ...OPEN, state: "landed" }, preview: null }))
    expect(screen.queryByRole("region", { name: "Diff" })).toBeNull()
  })
})
