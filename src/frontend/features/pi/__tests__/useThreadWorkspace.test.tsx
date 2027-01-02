// Tests of a thread's workspace Diff tab, with the API, the file panel and the diff view faked, and of how the workspace is polled.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { openWorkspace, sharedWorkspaceRead } from "@/__tests__/threadFixtures"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { useReviewNotes, type ReviewNote } from "@/features/editor/diff/review"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { liveThread, threadWorkspaceResource, watchThreadWorkspace } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"

// The shared request reads each of its threads through `readThreadWorkspace` too, whose calls thus count every read of a thread
const api = vi.hoisted(() => ({ fetchPiRepositories: vi.fn(async () => [{ name: "plain", path: "/repos/plain", worktrees_path: "/repos/worktrees/plain" }]), readThreadWorkspace: vi.fn(), readThreadWorkspaceChanges: vi.fn(), readThreadWorkspaceDiff: vi.fn(), sendToThread: vi.fn() }))
const fakes = vi.hoisted(() => ({ onOpen: vi.fn(), cwd: null as string | null, onChange: null as null | (() => void), onSaved: null as null | (() => void) }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/lib/client/streams/fileWatch", async (importOriginal) => ({
  ...await importOriginal<object>(),
  watchCheckouts: (paths: string[], onChange: () => void, listeners: { onSaved: () => void }) => {
    expect(paths).toEqual([OPEN.path])
    Object.assign(fakes, { onChange, onSaved: listeners.onSaved })
    return () => Object.assign(fakes, { onChange: null, onSaved: null })
  },
}))
vi.mock("@/features/editor/FilePanel", () => ({
  usePanelView: (_id: string, show: () => void, unmount: () => void) => {
    const open = () => { fakes.onOpen(); show() }
    return { isShown: false, open, close: unmount, toggle: open }
  },
  usePanelTabShown: () => true,
  PinnedPanel: ({ label, children }: { label: string; children: ReactNode }) => <section aria-label={label}>{children}</section>,
}))
vi.mock("@/features/editor/diff/DiffSurface", () => ({ DiffSurface: ({ root, start, headerAction }: { root: string; headerAction?: ReactNode; start?: { onChange: (start: string) => void } }) => <><p>diff of {root}</p>{headerAction}{start && <button type="button" onClick={() => start.onChange("session")}>Session start</button>}</> }))
vi.mock("@/features/editor/diff/DiffViewer", () => ({ DiffViewer: ({ root, onEditingChange }: { root: string; onEditingChange: (isEditing: boolean) => void }) => <>
  <p>checkout diff of {root}</p>
  <button type="button" onClick={() => onEditingChange(true)}>Edit</button>
  <button type="button" onClick={() => onEditingChange(false)}>End edit</button>
</> }))
vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: (_id: string, select: (state: unknown) => unknown) => select({ summary: { cwd: fakes.cwd } }) }))
vi.mock("../ThreadWorkspaceControls", () => ({
  ThreadWorkspaceControls: ({ onToggleDiff }: { onToggleDiff: () => void }) => <button type="button" onClick={onToggleDiff}>Diff</button>,
}))

import { useThreadWorkspace } from "../useThreadWorkspace"

const OPEN = openWorkspace()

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
  fakes.onOpen.mockClear()
  fireEvent.click(screen.getByRole("button", { name: "Diff" }))
  expect(fakes.onOpen).toHaveBeenCalledOnce()
  await screen.findByRole("region", { name: "Diff" })
  return threadId
}

const stateOf = (overrides: Partial<ThreadWorkspace> = {}): ThreadWorkspaceState => ({ workspace: { ...OPEN, ...overrides }, preview: null })

/** Watch the threads of `states`, which the backend answers as they stand there, and let their first reads end; ends the watches. */
async function watchThreads(states: Record<string, ThreadWorkspaceState>) {
  api.readThreadWorkspace.mockImplementation(async (threadId: string) => structuredClone(states[threadId]))
  const unwatches = Object.keys(states).map(watchThreadWorkspace)
  await vi.advanceTimersByTimeAsync(0)
  return () => unwatches.forEach((unwatch) => unwatch())
}

/** The threads each shared request asked for, in order. */
const sharedRequests = () => api.readThreadWorkspaceChanges.mock.calls.map(([versions]) => Object.keys(versions as object))

beforeEach(() => {
  api.readThreadWorkspaceChanges.mockImplementation(sharedWorkspaceRead(api.readThreadWorkspace))
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.clearAllMocks()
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

  it("reads the diff again whenever the workspace's folder reports a change or a further save", async () => {
    await openDiffTab(OPEN)
    await vi.waitFor(() => expect(api.readThreadWorkspaceDiff).toHaveBeenCalledTimes(1))
    act(() => fakes.onChange!())
    await vi.waitFor(() => expect(api.readThreadWorkspaceDiff).toHaveBeenCalledTimes(2))
    act(() => fakes.onSaved!())
    await vi.waitFor(() => expect(api.readThreadWorkspaceDiff).toHaveBeenCalledTimes(3))
  })

  it.each([
    { status: "running" as const, mode: "steer" },
    { status: "idle" as const, mode: "prompt" },
  ])("sends review comments as $mode to a thread that is $status and clears them", async ({ status, mode }) => {
    const threadId = await openDiffTab(OPEN, [NOTE])
    const { store } = liveThread(threadId)
    const { thread, ...state } = store.get()
    store.set({ ...state, thread: { ...thread, transcript: { ...thread.transcript, status } } })
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: /Send review/ })) })
    expect(api.sendToThread).toHaveBeenCalledWith(threadId, expect.stringContaining("rename one"), [], mode, mode === "prompt" ? expect.any(String) : undefined)
    expect(screen.queryByRole("button", { name: /Send review/ })).toBeNull()
  })

  it("polls a workspace with a pending follow-up at the fast pace", async () => {
    vi.useFakeTimers()
    const pending: ThreadWorkspace = { ...OPEN, follow_up: { kind: "merge", attempt: null, max_attempts: 2, waits_for: [] } }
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
    await act(() => vi.advanceTimersByTimeAsync(0))
    expect(api.readThreadWorkspace).toHaveBeenCalledTimes(1)
  })

  it("reads the threads of a beat in one request, the idle ones on every fifth", async () => {
    vi.useFakeTimers()
    const unwatch = await watchThreads({ idle1: stateOf(), idle2: stateOf(), reviewed: stateOf({ state: "reviewing" }) })
    await vi.advanceTimersByTimeAsync(10_000)
    unwatch()
    const fastBeat = ["reviewed"]
    expect(sharedRequests()).toEqual([fastBeat, fastBeat, fastBeat, fastBeat, ["idle1", "idle2", "reviewed"]])
  })

  it("reads threads held already in one request when their watches begin together", async () => {
    vi.useFakeTimers()
    const states = { row1: stateOf(), row2: stateOf() }
    const unwatch = await watchThreads(states)
    unwatch()
    const unwatchAgain = await watchThreads(states)
    unwatchAgain()
    expect(sharedRequests()).toEqual([["row1", "row2"]])
  })

  it("keeps the other threads of a request current when one cannot be read", async () => {
    vi.useFakeTimers()
    const unwatch = await watchThreads({ failing: stateOf(), other: stateOf() })
    api.readThreadWorkspace.mockImplementation(async (threadId: string) => {
      if (threadId === "failing") throw new Error("503")
      return stateOf({ behind: 3 })
    })
    await vi.advanceTimersByTimeAsync(10_000)
    unwatch()
    expect(threadWorkspaceResource("other").get()).toEqual(stateOf({ behind: 3 }))
    expect(threadWorkspaceResource("failing").get()).toEqual(stateOf())
  })

  it("reads a thread by itself that the shared request did not wait for", async () => {
    vi.useFakeTimers()
    const unwatch = await watchThreads({ late: stateOf() })
    api.readThreadWorkspaceChanges.mockResolvedValue({ changed: {}, failed: {}, late: ["late"] })
    api.readThreadWorkspace.mockResolvedValue(stateOf({ behind: 3 }))
    await vi.advanceTimersByTimeAsync(10_000)
    unwatch()
    expect(threadWorkspaceResource("late").get()).toEqual(stateOf({ behind: 3 }))
  })

  it("never replaces an action's answer by a shared one requested before it", async () => {
    vi.useFakeTimers()
    const unwatch = await watchThreads({ merged: stateOf() })
    const older = Promise.withResolvers<object>()
    api.readThreadWorkspaceChanges.mockReturnValueOnce(older.promise)
    await vi.advanceTimersByTimeAsync(10_000)

    const landing = stateOf({ state: "landing" })
    api.readThreadWorkspace.mockResolvedValue(landing)
    threadWorkspaceResource("merged").set(landing)
    const states: (string | undefined)[] = []
    const unsubscribe = threadWorkspaceResource("merged").subscribe(() => states.push(threadWorkspaceResource("merged").get()?.workspace?.state))
    older.resolve({ changed: { merged: { version: "older", state: stateOf({ behind: 3 }) } }, failed: {}, late: [] })
    await vi.advanceTimersByTimeAsync(2_000)
    unsubscribe()
    unwatch()
    expect(states).toEqual([])
    expect(threadWorkspaceResource("merged").get()).toEqual(landing)
  })

  it("names the version of the state it holds, and none for one an action answered", async () => {
    vi.useFakeTimers()
    const state = stateOf()
    const unwatch = await watchThreads({ versioned: state })
    await vi.advanceTimersByTimeAsync(20_000)
    expect(api.readThreadWorkspaceChanges).toHaveBeenLastCalledWith({ versioned: JSON.stringify(state) }, expect.anything())
    threadWorkspaceResource("versioned").set(stateOf({ branch: "ws/renamed" }))
    await vi.advanceTimersByTimeAsync(10_000)
    unwatch()
    expect(api.readThreadWorkspaceChanges).toHaveBeenLastCalledWith({ versioned: null }, expect.anything())
    expect(threadWorkspaceResource("versioned").get()).toEqual(state)
  })

  it("shows the checkout's uncommitted changes once the workspace ended", async () => {
    const threadId = await openDiffTab(OPEN)
    act(() => threadWorkspaceResource(threadId).set({ workspace: { ...OPEN, state: "landed" }, preview: null }))
    expect(await screen.findByText(`checkout diff of ${OPEN.repo}`)).toBeVisible()
    expect(screen.queryByText(`diff of ${OPEN.branch}`)).toBeNull()
  })

  it("keeps the checkout's diff while a file is edited in it, also when a worktree opens", async () => {
    const landed: ThreadWorkspace = { ...OPEN, state: "landed" }
    const threadId = await openDiffTab(landed)
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }))
    act(() => threadWorkspaceResource(threadId).set({ workspace: OPEN, preview: null }))
    expect(screen.getByText(`checkout diff of ${OPEN.repo}`)).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "End edit" }))
    expect(await screen.findByText(`diff of ${OPEN.branch}`)).toBeVisible()
  })

  it("shows the uncommitted changes of the whole checkout for a session in a subfolder without a workspace", async () => {
    fakes.cwd = "/repos/plain/packages/a"
    api.readThreadWorkspace.mockResolvedValue({ workspace: null, preview: null })
    render(<Harness threadId="without-workspace" />)
    fireEvent.click(screen.getByRole("button", { name: "Diff" }))
    expect(await screen.findByText("checkout diff of /repos/plain")).toBeVisible()
  })
})
