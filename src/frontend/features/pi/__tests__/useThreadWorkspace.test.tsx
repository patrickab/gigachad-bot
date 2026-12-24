// Tests of a thread's workspace Diff tab (useThreadWorkspace) with the API, the file panel and the review session faked:
// Diff and Reload read the diff again, review comments go as `steer` while the thread runs and as `prompt` otherwise,
// and the tab hides once the workspace ended. Also the poll (`watchThreadWorkspace`): fast while a follow-up is pending, and
// none for a thread in an app tab behind another one, which is read at once when its tab comes to the front.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import type { ReactNode } from "react"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { threadWorkspaceResource, watchThreadWorkspace } from "@/lib/client"
import type { ThreadWorkspace } from "@/lib/domain/threads"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), readThreadWorkspaceDiff: vi.fn(), sendToThread: vi.fn() }))
const fakes = vi.hoisted(() => ({ running: false, target: undefined as undefined | { send: (text: string) => Promise<unknown> } }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/features/editor/FilePanel", () => ({
  PinnedPanel: ({ label, children }: { label: string; children: ReactNode }) => <section aria-label={label}>{children}</section>,
}))
vi.mock("@/features/editor/diff/BranchDiff", () => ({ BranchDiff: ({ root }: { root: string }) => <p>diff of {root}</p> }))
vi.mock("@/features/editor/diff/useReviewSession", () => ({
  useReviewSession: (_root: string, target: typeof fakes.target) => {
    fakes.target = target
    return { notes: [], sending: false, sendError: "" }
  },
}))
vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: () => fakes.running }))
vi.mock("../ThreadWorkspaceControls", () => ({
  ThreadWorkspaceControls: ({ onDiff }: { onDiff: () => void }) => <button type="button" onClick={onDiff}>Diff</button>,
}))

import { useThreadWorkspace } from "../useThreadWorkspace"

const OPEN: ThreadWorkspace = {
  id: "w1", title: "Session", repo: "/w/repo", branch: "ws/session", target: "master", path: "/w/worktrees/repo/1",
  state: "open", behind: 0, conflict: null, last_land: null, review: null, follow_up: null,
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

/** Render a fresh thread whose workspace reads as `workspace`, and open its Diff tab. */
async function openDiffTab(workspace: ThreadWorkspace) {
  threadCount += 1
  const threadId = `t${threadCount}`
  api.readThreadWorkspace.mockResolvedValue({ workspace, preview: null })
  api.readThreadWorkspaceDiff.mockResolvedValue({ base: "abc", diff: "", files: [] })
  render(<Harness threadId={threadId} />)
  expect(screen.queryByRole("region", { name: "Diff" })).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "Diff" }))
  await screen.findByRole("region", { name: "Diff" })
  return threadId
}

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.clearAllMocks()
  fakes.running = false
  fakes.target = undefined
})

describe("useThreadWorkspace", () => {
  it("shows the branch's diff in the tab once the diff view has loaded", async () => {
    await openDiffTab(OPEN)
    expect(await screen.findByText("diff of ws/session")).toBeInTheDocument()
  })

  it("reads the diff again on each Diff click and on Reload", async () => {
    await openDiffTab(OPEN)
    await vi.waitFor(() => expect(api.readThreadWorkspaceDiff).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByRole("button", { name: "Diff" }))
    await vi.waitFor(() => expect(api.readThreadWorkspaceDiff).toHaveBeenCalledTimes(2))
    fireEvent.click(screen.getByRole("button", { name: "Reload the diff" }))
    await vi.waitFor(() => expect(api.readThreadWorkspaceDiff).toHaveBeenCalledTimes(3))
  })

  it.each([
    { running: true, mode: "steer" },
    { running: false, mode: "prompt" },
  ])("sends review comments as $mode when running is $running", async ({ running, mode }) => {
    fakes.running = running
    const threadId = await openDiffTab(OPEN)
    await act(async () => { await fakes.target?.send("the review") })
    expect(api.sendToThread).toHaveBeenCalledWith(threadId, "the review", [], mode)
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
