// Tests of a thread's workspace controls in the composer row (ThreadWorkspaceControls) over the workspace's states, with the API faked:
// what each state and pending follow-up offers (Diff, Review, Merge, Fix findings, nothing), what its details show, the reason of a refused Merge, the
// findings Fix findings sends (sent by useThreadWorkspace's `useSendToThread`), the rename of the branch, and the full run after a merge with its
// fix task.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { ApiError, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), reviewThreadWorkspace: vi.fn(), landThreadWorkspace: vi.fn(), renameThreadWorkspace: vi.fn(), sendToThread: vi.fn() }))
const thread = vi.hoisted(() => ({ isRunning: false }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: () => thread.isRunning }))

import { AgentWindowContext } from "../agentWindow"
import { ThreadWorkspaceControls } from "../ThreadWorkspaceControls"
import { useSendToThread } from "../useThreadWorkspace"

const OPEN: ThreadWorkspace = {
  id: "w1", title: "Session", repo: "/w/repo", branch: "ws/session", target: "master", path: "/w/worktrees/repo/1",
  state: "open", behind: 0, conflict: null, last_land: null, review: null, follow_up: null,
}

const REVIEWED: ThreadWorkspace = { ...OPEN, review: { state: "done", verdict: "approve", findings: ["Missing test", "Typo in header"], has_brief: false } }
const LANDED: ThreadWorkspace = {
  ...OPEN, state: "landed", path: null, last_land: { ok: true, commit: "abc1234def", reason: null, detail: null },
}

const openAgentWindow = vi.fn()

let threadCount = 0

function Controls({ threadId, onDiff }: { threadId: string; onDiff: () => void }) {
  return <ThreadWorkspaceControls threadId={threadId} onDiff={onDiff} onSend={useSendToThread(threadId)} />
}

/** Render the controls of a fresh thread whose workspace reads as `workspace`; the visible state once read. */
async function renderControls(workspace: ThreadWorkspace | null, onDiff = () => {}) {
  threadCount += 1
  const state: ThreadWorkspaceState = { workspace, preview: null }
  api.readThreadWorkspace.mockResolvedValue(state)
  const threadId = `t${threadCount}`
  const view = render(
    <AgentWindowContext.Provider value={openAgentWindow}><Controls threadId={threadId} onDiff={onDiff} /></AgentWindowContext.Provider>,
  )
  await vi.waitFor(() => expect(threadWorkspaceResource(threadId).get()).toEqual(state))
  if (workspace) await screen.findByRole("button", { name: /^Workspace / })
  return view
}

const actionNames = () => screen.queryAllByRole("button").map((button) => button.textContent).filter((name) => name === "Diff" || name === "Review" || name === "Merge" || name === "Fix findings")

const openDetails = () => fireEvent.click(screen.getByRole("button", { name: /^Workspace / }))

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  thread.isRunning = false
})

describe("ThreadWorkspaceControls", () => {
  it("renders nothing for a thread without a workspace", async () => {
    const { container } = await renderControls(null)
    expect(container).toBeEmptyDOMElement()
  })

  it.each<{ name: string; workspace: ThreadWorkspace; label: string; actions: string[]; details: string[] }>([
    { name: "open", workspace: OPEN, label: "open", actions: ["Diff", "Review", "Merge"], details: ["ws/session → master"] },
    { name: "open and behind", workspace: { ...OPEN, behind: 3 }, label: "3 behind", actions: ["Diff", "Review", "Merge"], details: ["3 commits behind master"] },
    {
      name: "conflict", workspace: { ...OPEN, state: "conflict", conflict: { files: ["src/a.py", "src/b.ts"], target: "master" } },
      label: "conflict", actions: ["Diff", "Merge"], details: ["src/a.py", "src/b.ts"],
    },
    { name: "reviewing", workspace: { ...OPEN, state: "reviewing", review: { state: "running", verdict: null, findings: [], has_brief: false } }, label: "reviewing", actions: ["Diff"], details: ["Review running…"] },
    { name: "landing", workspace: { ...OPEN, state: "landing" }, label: "merging", actions: ["Diff"], details: ["Merging into master…"] },
    {
      name: "done review", workspace: { ...OPEN, review: { state: "done", verdict: "changes", findings: ["Missing test", "Typo in header"], has_brief: false } },
      label: "changes requested", actions: ["Diff", "Review", "Merge", "Fix findings"], details: ["Review: changes requested", "Missing test", "Typo in header"],
    },
    {
      name: "failed landing", workspace: { ...OPEN, last_land: { ok: false, commit: null, reason: "gates", detail: "pytest: 2 failed" } },
      label: "merge failed", actions: ["Diff", "Review", "Merge"], details: ["Merge failed: the gates failed", "pytest: 2 failed"],
    },
    {
      name: "pending brief", workspace: { ...REVIEWED, follow_up: { kind: "brief", attempt: null } },
      label: "writing brief", actions: ["Diff"], details: ["The agent is writing the brief"],
    },
    {
      name: "pending fix of failed gates", workspace: { ...REVIEWED, last_land: { ok: false, commit: null, reason: "gates", detail: null }, follow_up: { kind: "fix", attempt: 1 } },
      label: "fixing merge", actions: ["Diff"], details: ["fixing the failed merge (attempt 1 of 2)"],
    },
    {
      name: "pending fix of a conflict", workspace: { ...OPEN, state: "conflict", follow_up: { kind: "fix", attempt: 2 } },
      label: "fixing merge", actions: ["Diff"], details: ["fixing the failed merge (attempt 2 of 2)"],
    },
    {
      name: "review without a brief", workspace: REVIEWED,
      label: "approved", actions: ["Diff", "Review", "Merge", "Fix findings"], details: ["Reviewed without the agent's brief."],
    },
    {
      name: "landed", workspace: LANDED,
      label: "merged", actions: [], details: ["Merged as abc1234"],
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
    { name: "released", workspace: { ...OPEN, state: "released", path: null }, label: "released", actions: [], details: ["The workspace was released."] },
  ])("$name shows $label and offers $actions", async ({ workspace, label, actions, details }) => {
    await renderControls(workspace)
    expect(screen.getByRole("button", { name: `Workspace ws/session: ${label}` })).toBeInTheDocument()
    expect(actionNames()).toEqual([])
    openDetails()
    const shownDetails = await screen.findByRole("dialog", { name: "Workspace" })
    expect(actionNames()).toEqual(actions)
    for (const text of details) expect(shownDetails).toHaveTextContent(text)
  })

  it("shows the route's message when Merge is refused", async () => {
    api.landThreadWorkspace.mockRejectedValue(new ApiError("Landing already in flight", 409, "refused"))
    await renderControls(OPEN)
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: "Merge" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Merge refused: Landing already in flight")
  })

  it("shows the answered state once Review is accepted", async () => {
    api.reviewThreadWorkspace.mockResolvedValue({ workspace: { ...OPEN, state: "reviewing", review: { state: "running", verdict: null, findings: [] } }, preview: null })
    await renderControls(OPEN)
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: "Review" }))
    expect(await screen.findByRole("button", { name: "Workspace ws/session: reviewing" })).toBeInTheDocument()
    expect(actionNames()).toEqual(["Diff"])
  })

  it.each([
    { isRunning: true, mode: "steer" },
    { isRunning: false, mode: "prompt" },
  ])("sends every finding once on a double click, as $mode", async ({ isRunning, mode }) => {
    thread.isRunning = isRunning
    api.sendToThread.mockResolvedValue(undefined)
    await renderControls(REVIEWED)
    openDetails()
    const button = await screen.findByRole("button", { name: "Fix findings" })
    expect(api.sendToThread).not.toHaveBeenCalled()
    fireEvent.click(button)
    fireEvent.click(button)
    await vi.waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument())
    expect(api.sendToThread).toHaveBeenCalledExactlyOnceWith(
      expect.any(String), "Fix these review findings:\n\n- Missing test\n- Typo in header", [], mode,
    )
  })

  it.each<{ name: string; workspace: ThreadWorkspace }>([
    { name: "a review without findings", workspace: { ...OPEN, review: { state: "done", verdict: "approve", findings: [], has_brief: false } } },
    { name: "a conflict", workspace: { ...REVIEWED, state: "conflict" } },
  ])("offers no Fix findings for $name", async ({ workspace }) => {
    await renderControls(workspace)
    openDetails()
    await screen.findByRole("dialog", { name: "Workspace" })
    expect(screen.queryByRole("button", { name: "Fix findings" })).not.toBeInTheDocument()
  })

  it("shows why the findings could not be sent", async () => {
    api.sendToThread.mockRejectedValue(new ApiError("Thread is busy", 409, "refused"))
    await renderControls(REVIEWED)
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: "Fix findings" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Fix findings refused: Thread is busy")
  })

  it("shows only the branch icon, the state in its label and details", async () => {
    await renderControls({ ...OPEN, behind: 23 })
    const trigger = screen.getByRole("button", { name: "Workspace ws/session: 23 behind" })
    expect(trigger).toHaveTextContent("")
    openDetails()
    expect(await screen.findByRole("dialog", { name: "Workspace" })).toHaveTextContent("23 commits behind master")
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
