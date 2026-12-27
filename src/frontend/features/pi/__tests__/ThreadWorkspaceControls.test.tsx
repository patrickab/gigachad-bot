// Tests of a thread's workspace controls in the composer row (ThreadWorkspaceControls) over the workspace's states, with the API faked:
// what each state and pending follow-up offers (Diff, the review, Merge now, nothing), what its details show, the sessions a pending merge
// waits for, the reason of a refused Merge, where the session is by its live summary's `isReadOnly`,
// the rename of the branch, and the full run after a merge with its fix task.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { ApiError, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), reviewThreadWorkspace: vi.fn(), landThreadWorkspace: vi.fn(), renameThreadWorkspace: vi.fn() }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))

import { AgentWindowContext } from "@/features/factory/panel/agentWindow"
import { ThreadWorkspaceControls } from "../ThreadWorkspaceControls"
import { backend, installFakeThreadBackend, resetFakeThreadBackend, socket, threadSummary } from "./fakeThreadBackend"

const OPEN: ThreadWorkspace = {
  id: "w1", title: "Session", repo: "/w/repo", branch: "ws/session", target: "master", path: "/w/worktrees/repo/1",
  state: "open", behind: 0, conflict: null, last_land: null, review: null, follow_up: null, has_uncommitted_changes: false, has_unmerged_work: false,
}

const REVIEWED: ThreadWorkspace = { ...OPEN, review: { state: "done", verdict: "approve", findings: ["Missing test", "Typo in header"], has_brief: false } }
const LANDED: ThreadWorkspace = {
  ...OPEN, state: "landed", path: null, last_land: { ok: true, commit: "abc1234def", reason: null, detail: null },
}

const openAgentWindow = vi.fn()

let threadCount = 0

/** Render the controls of a fresh thread whose workspace reads as `workspace`; the visible state once read. */
async function renderControls(workspace: ThreadWorkspace | null, onDiff = () => {}, onToggleDiff = () => {}) {
  threadCount += 1
  const state: ThreadWorkspaceState = { workspace, preview: null }
  api.readThreadWorkspace.mockResolvedValue(state)
  const threadId = `t${threadCount}`
  const view = render(
    <AgentWindowContext.Provider value={openAgentWindow}><ThreadWorkspaceControls threadId={threadId} onDiff={onDiff} onToggleDiff={onToggleDiff} /></AgentWindowContext.Provider>,
  )
  await vi.waitFor(() => expect(threadWorkspaceResource(threadId).get()).toEqual(state))
  if (workspace) await screen.findByRole("button", { name: /^Workspace / })
  return view
}

const actionNames = () => screen.queryAllByRole("button").map((button) => button.textContent).filter((name) => name === "Diff" || name === "Review, fix & merge" || name === "Merge now")

const openDetails = () => fireEvent.click(screen.getByRole("button", { name: /^Workspace / }))

/** The engine moved the thread: its summary reads anew and the socket announces the change. */
function moveThread(threadId: string, isReadOnly: boolean) {
  backend.threads.set(threadId, { summary: threadSummary(threadId, { isReadOnly }), items: [] })
  socket().frame({ type: "threads_changed", threadIds: [threadId] })
}

beforeAll(() => installFakeThreadBackend())

afterEach(() => {
  cleanup()
  resetFakeThreadBackend()
  vi.clearAllMocks()
})

describe("ThreadWorkspaceControls", () => {
  it("renders nothing for a thread without a workspace", async () => {
    const { container } = await renderControls(null)
    expect(container).toBeEmptyDOMElement()
  })

  it.each<{ name: string; workspace: ThreadWorkspace; label: string; actions: string[]; details: string[] }>([
    { name: "open", workspace: OPEN, label: "open", actions: ["Diff", "Review, fix & merge", "Merge now"], details: ["ws/session → master"] },
    { name: "open and behind", workspace: { ...OPEN, behind: 3 }, label: "3 behind", actions: ["Diff", "Review, fix & merge", "Merge now"], details: ["3 commits behind master"] },
    {
      name: "conflict", workspace: { ...OPEN, state: "conflict", conflict: { files: ["src/a.py", "src/b.ts"], target: "master" } },
      label: "conflict", actions: ["Diff", "Merge now"], details: ["src/a.py", "src/b.ts"],
    },
    { name: "reviewing", workspace: { ...OPEN, state: "reviewing", review: { state: "running", verdict: null, findings: [], has_brief: false } }, label: "reviewing", actions: ["Diff"], details: ["Review running…"] },
    { name: "landing", workspace: { ...OPEN, state: "landing" }, label: "merging", actions: ["Diff"], details: ["Merging into master…"] },
    {
      name: "done review", workspace: { ...OPEN, review: { state: "done", verdict: "changes", findings: ["Missing test", "Typo in header"], has_brief: false } },
      label: "changes requested", actions: ["Diff", "Review, fix & merge", "Merge now"], details: ["Review: changes requested", "Missing test", "Typo in header"],
    },
    {
      name: "failed landing", workspace: { ...OPEN, last_land: { ok: false, commit: null, reason: "gates", detail: "pytest: 2 failed" } },
      label: "merge failed", actions: ["Diff", "Review, fix & merge", "Merge now"], details: ["Merge failed: the gates failed", "pytest: 2 failed"],
    },
    {
      name: "scheduled merge", workspace: { ...REVIEWED, follow_up: { kind: "merge", attempt: null, waits_for: [] } },
      label: "merge scheduled", actions: ["Diff"], details: ["The merge starts once the agent's turn ends; a message to the agent delays it until it answered, and it holds the merge if you object."],
    },
    {
      name: "pending fix of failed gates", workspace: { ...REVIEWED, last_land: { ok: false, commit: null, reason: "gates", detail: null }, follow_up: { kind: "fix", attempt: 1, waits_for: [] } },
      label: "fixing merge", actions: ["Diff"], details: ["fixing the failed merge (attempt 1 of 2)"],
    },
    {
      name: "pending fix of a conflict", workspace: { ...OPEN, state: "conflict", follow_up: { kind: "fix", attempt: 2, waits_for: [] } },
      label: "fixing merge", actions: ["Diff"], details: ["fixing the failed merge (attempt 2 of 2)"],
    },
    {
      name: "review without a brief", workspace: REVIEWED,
      label: "approved", actions: ["Diff", "Review, fix & merge", "Merge now"], details: ["Reviewed without the agent's brief."],
    },
    {
      name: "landed", workspace: LANDED,
      label: "merged", actions: [], details: ["Merged as abc1234"],
    },
    {
      name: "landed with work left on the branch",
      workspace: { ...LANDED, last_land: { ok: true, commit: "abc1234def", reason: null, detail: "the branch ws/session stays: it holds work that did not land on master" } },
      label: "merged", actions: [], details: ["Merged as abc1234", "the branch ws/session stays: it holds work that did not land on master"],
    },
    {
      name: "full run running", workspace: { ...LANDED, full_run: { state: "running", failing: null, fix_task: null } },
      label: "merged, full run running", actions: [], details: ["Merged as abc1234", "Full run running…"],
    },
    {
      name: "full run passed", workspace: { ...LANDED, full_run: { state: "passed", failing: null, fix_task: null } },
      label: "merged, full run passed", actions: [], details: ["Full run passed"],
    },
    {
      name: "full run broken", workspace: { ...LANDED, full_run: { state: "error", failing: "no worktree", fix_task: null } },
      label: "merged, full run could not run", actions: [], details: ["Full run could not run", "no worktree"],
    },
    { name: "released", workspace: { ...OPEN, state: "released", path: null }, label: "parked", actions: [], details: ["Its folder was freed. The next message continues on this branch."] },
  ])("$name shows $label and offers $actions", async ({ workspace, label, actions, details }) => {
    await renderControls(workspace)
    expect(screen.getByRole("button", { name: `Workspace ws/session: ${label}` })).toBeInTheDocument()
    expect(actionNames()).toEqual([])
    openDetails()
    const shownDetails = await screen.findByRole("dialog", { name: "Workspace" })
    expect(actionNames()).toEqual(actions)
    for (const text of details) expect(shownDetails).toHaveTextContent(text)
  })

  it.each<{ name: string; workspace: ThreadWorkspace; label: string; color: string | null }>([
    { name: "committed", workspace: { ...OPEN, has_uncommitted_changes: false }, label: "open", color: null },
    { name: "uncommitted", workspace: { ...OPEN, has_uncommitted_changes: true }, label: "open, uncommitted changes", color: "text-warning" },
    { name: "committed but unmerged", workspace: { ...OPEN, has_unmerged_work: true }, label: "open, not merged", color: "text-warning" },
    { name: "uncommitted with a conflict", workspace: { ...OPEN, state: "conflict", has_uncommitted_changes: true }, label: "conflict, uncommitted changes", color: "text-danger" },
  ])("tells uncommitted changes by color and in words, a conflict's red first: $name", async ({ workspace, label, color }) => {
    await renderControls(workspace)
    const trigger = screen.getByRole("button", { name: `Workspace ws/session: ${label}` })
    const colors = [...trigger.querySelector("svg")!.classList].filter((name) => name === "text-warning" || name === "text-danger")
    expect(colors).toEqual(color ? [color] : [])
    openDetails()
    const details = await screen.findByRole("dialog", { name: "Workspace" })
    expect(details.textContent?.includes("Uncommitted changes in the worktree")).toBe(workspace.has_uncommitted_changes)
  })

  it.each<{ name: string; workspace: Partial<ThreadWorkspace>; look: string[] }>([
    { name: "reviewing", workspace: { state: "reviewing" }, look: ["text-warning", "animate-pulse"] },
    { name: "merging", workspace: { state: "landing" }, look: ["text-warning", "animate-pulse"] },
    { name: "merging with uncommitted changes", workspace: { state: "landing", has_uncommitted_changes: true }, look: ["text-warning", "animate-pulse"] },
    { name: "merge scheduled", workspace: { follow_up: { kind: "merge", attempt: 0, waits_for: [] } }, look: ["text-warning", "animate-pulse"] },
    { name: "uncommitted only", workspace: { has_uncommitted_changes: true }, look: ["text-warning"] },
    { name: "conflict", workspace: { state: "conflict", has_uncommitted_changes: true }, look: ["text-danger"] },
    { name: "merged, its full run going", workspace: { ...LANDED, full_run: { state: "running", failing: null, fix_task: null } }, look: [] },
  ])("pulses yellow only while a review or merge runs or is due: $name", async ({ workspace, look }) => {
    await renderControls({ ...OPEN, ...workspace })
    const icon = screen.getByRole("button", { name: /^Workspace / }).querySelector("svg")!
    expect(["text-warning", "text-danger", "animate-pulse"].filter((name) => icon.classList.contains(name))).toEqual(look)
  })

  it.each<{ name: string; workspace: ThreadWorkspace; readingNote: string }>([
    { name: "open", workspace: OPEN, readingNote: "the next message takes the agent back into the worktree" },
    { name: "landing", workspace: { ...OPEN, state: "landing" }, readingNote: "does not delay the merge" },
    {
      name: "after a failed merge", workspace: { ...OPEN, last_land: { ok: false, commit: null, reason: "gates", detail: null } },
      readingNote: "the next message takes the agent back into the worktree",
    },
    { name: "landed", workspace: LANDED, readingNote: "The next message is answered from the main checkout" },
  ])("shows the session's place by its live summary: $name", async ({ workspace, readingNote }) => {
    const threadId = `t${threadCount + 1}`
    backend.threads.set(threadId, { summary: threadSummary(threadId, { isReadOnly: true }), items: [] })
    await renderControls(workspace)
    socket()
    expect(await screen.findByText("Read-only")).toBeInTheDocument()
    openDetails()
    expect(await screen.findByRole("dialog", { name: "Workspace" })).toHaveTextContent(readingNote)

    moveThread(threadId, false)
    await vi.waitFor(() => expect(screen.queryByText("Read-only")).not.toBeInTheDocument())
  })

  it.each<{ kind: "merge" | "fix"; attempt: number | null }>([
    { kind: "merge", attempt: null },
    { kind: "fix", attempt: 1 },
  ])("names the sessions a pending $kind waits for", async ({ kind, attempt }) => {
    const shownThreadId = `t${threadCount + 1}`
    await renderControls({
      ...OPEN,
      follow_up: {
        kind, attempt, waits_for: [
          { thread_id: shownThreadId, title: "Build the form", is_side_question: false },
          { thread_id: "fork", title: "Try another form", is_side_question: false },
          { thread_id: "side", title: null, is_side_question: true },
        ],
      },
    })
    openDetails()
    await screen.findByRole("dialog", { name: "Workspace" })
    const names = screen.getAllByRole("listitem").map((item) => item.textContent)
    expect(names).toEqual(["This session", "Try another form", "Untitled session (side question)"])
  })

  it("shows the route's message when Merge is refused", async () => {
    api.landThreadWorkspace.mockRejectedValue(new ApiError("Landing already in flight", 409, "refused"))
    await renderControls(OPEN)
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: "Merge now" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Merge now refused: Landing already in flight")
  })

  it("closes the details once Review is accepted, as the chat goes on", async () => {
    api.reviewThreadWorkspace.mockResolvedValue({ workspace: OPEN, preview: null })
    await renderControls(OPEN)
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: "Review, fix & merge" }))
    await vi.waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument())
    expect(api.reviewThreadWorkspace).toHaveBeenCalledOnce()
  })

  it("shows a failed full run in its label and opens the fix task it names", async () => {
    const fixTask = { id: "task-9", title: "Repair master" }
    await renderControls({ ...LANDED, full_run: { state: "failed", failing: "bash factory/gates.sh", fix_task: fixTask } })
    expect(screen.getByRole("button", { name: "Workspace ws/session: merged, full run failed" })).toBeInTheDocument()
    openDetails()
    expect(await screen.findByRole("dialog", { name: "Workspace" })).toHaveTextContent("bash factory/gates.sh")
    fireEvent.click(screen.getByRole("button", { name: "Repair master" }))
    expect(openAgentWindow).toHaveBeenCalledExactlyOnceWith("coder:task-9")
  })

  it("reads a merged workspace again for its full run and for the fresh one the next message opens", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      await renderControls({ ...LANDED, full_run: { state: "running", failing: null, fix_task: null } })
      const passed: ThreadWorkspace = { ...LANDED, full_run: { state: "passed", failing: null, fix_task: null } }
      api.readThreadWorkspace.mockResolvedValue({ workspace: passed, preview: null })
      await act(() => vi.advanceTimersByTimeAsync(60_000))
      expect(screen.getByRole("button", { name: "Workspace ws/session: merged, full run passed" })).toBeInTheDocument()
      api.readThreadWorkspace.mockResolvedValue({ workspace: { ...OPEN, branch: "ws/fresh" }, preview: null })
      await act(() => vi.advanceTimersByTimeAsync(60_000))
      expect(screen.getByRole("button", { name: /^Workspace ws\/fresh: / })).toBeInTheDocument()
    } finally {
      vi.useRealTimers()
    }
  })

  it("asks for the diff on Diff", async () => {
    const onDiff = vi.fn()
    await renderControls(OPEN, onDiff)
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: "Diff" }))
    expect(onDiff).toHaveBeenCalledOnce()
  })

  it("runs the keys of the review and the merge only while the details are open, none in a text field", async () => {
    const onDiff = vi.fn()
    api.reviewThreadWorkspace.mockResolvedValue({ workspace: REVIEWED, preview: null })
    await renderControls(OPEN, undefined, onDiff)
    for (const key of ["r", "m"]) fireEvent.keyDown(document.body, { key })
    expect(api.reviewThreadWorkspace).not.toHaveBeenCalled()
    expect(api.landThreadWorkspace).not.toHaveBeenCalled()

    openDetails()
    const field = document.createElement("textarea")
    document.body.append(field)
    fireEvent.keyDown(field, { key: "d" })
    field.remove()
    expect(onDiff).not.toHaveBeenCalled()
    fireEvent.keyDown(document.body, { key: "d" })
    expect(onDiff).toHaveBeenCalledOnce()
    openDetails()
    fireEvent.keyDown(document.body, { key: "r" })
    await vi.waitFor(() => expect(api.reviewThreadWorkspace).toHaveBeenCalledOnce())
  })

  it("opens the diff by its key with the details closed, but not from a text field or behind a dialog", async () => {
    const onDiff = vi.fn()
    await renderControls(OPEN, undefined, onDiff)
    const field = document.createElement("textarea")
    const dialog = document.createElement("div")
    dialog.setAttribute("aria-modal", "true")
    document.body.append(field, dialog)
    fireEvent.keyDown(field, { key: "d" })
    fireEvent.keyDown(document.body, { key: "d" })
    field.remove()
    expect(onDiff).not.toHaveBeenCalled()
    // A window of a background tab
    dialog.hidden = true
    fireEvent.keyDown(document.body, { key: "d" })
    dialog.remove()
    expect(onDiff).toHaveBeenCalledOnce()
  })

  it("does not offer the diff key of a landed workspace", async () => {
    const onDiff = vi.fn()
    await renderControls(LANDED, undefined, onDiff)
    fireEvent.keyDown(document.body, { key: "d" })
    expect(onDiff).not.toHaveBeenCalled()
  })

  it("does not offer the merge key of a landed workspace", async () => {
    await renderControls(LANDED)
    openDetails()
    fireEvent.keyDown(document.body, { key: "m" })
    expect(api.landThreadWorkspace).not.toHaveBeenCalled()
  })

  it("renames the branch on a double-click, Enter saving the new name", async () => {
    api.renameThreadWorkspace.mockResolvedValue({ workspace: { ...OPEN, branch: "fix/form" }, preview: null })
    await renderControls(OPEN)
    openDetails()
    fireEvent.doubleClick(await screen.findByText("ws/session"))
    const field = screen.getByRole("textbox", { name: "Branch name" })
    field.textContent = " fix/form "
    fireEvent.keyDown(field, { key: "Enter" })
    expect(await screen.findByRole("button", { name: "Workspace fix/form: open" })).toBeInTheDocument()
    expect(api.renameThreadWorkspace).toHaveBeenCalledExactlyOnceWith(expect.any(String), "fix/form")
  })

  it("keeps the branch on Escape", async () => {
    await renderControls(OPEN)
    openDetails()
    fireEvent.doubleClick(await screen.findByText("ws/session"))
    fireEvent.keyDown(screen.getByRole("textbox", { name: "Branch name" }), { key: "Escape" })
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument()
    expect(api.renameThreadWorkspace).not.toHaveBeenCalled()
  })
})
