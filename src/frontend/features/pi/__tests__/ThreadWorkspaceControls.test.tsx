// A thread's workspace controls: its state, its way to the target and the actions on it.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { ApiError, threadWorkspaceResource } from "@/lib/client"
import { SEVERITIES } from "@/lib/domain/severities"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), readThreadWorkspaceChanges: vi.fn(), retryThreadWorkspace: vi.fn(), renameThreadWorkspace: vi.fn() }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))

import { AgentWindowContext } from "@/features/factory/panel/agentWindow"
import "@/components/content/markdown/MarkdownRenderer"
import { ThreadWorkspaceControls } from "../ThreadWorkspaceControls"
import { backend, installFakeThreadBackend, resetFakeThreadBackend, socket } from "@/__tests__/threadBackend"
import { openWorkspace, sharedWorkspaceRead, threadSummary } from "@/__tests__/threadFixtures"

const OPEN = openWorkspace()

const UNDISPUTED = { kept_open_because: null, is_disputed: false, ruling: null }

/** Two findings, the first fixed and the second rejected, then approved. */
const FIXED: ThreadWorkspace["review_rounds"] = [{
  number: 1, state: "done", verdict: "changes", started_at: "2026-01-01T10:00:00Z", ended_at: "2026-01-01T10:03:07Z", summary: "One dialog bug.", is_summarizing: false,
  findings: [
    { id: "f1", severity: "high", file: "src/app/page.tsx", line: 32, claim: "The dialog calls `close` before the save ended", failing_scenario: "Save, then close", fix: "Wait for it", problem: "The dialog closes too early", implications: ["Input is lost"], answer: "fixed", note: "It waits for the save", ...UNDISPUTED },
    { id: "f2", severity: "medium", file: "src/app/page.tsx", line: null, claim: "Typo in header", failing_scenario: null, fix: null, problem: null, implications: [], answer: "rejected", note: "The name is right", ...UNDISPUTED },
  ],
  fix: { summary: "The dialog waits." },
  fixed_at: "2026-01-01T10:05:07Z",
}, { number: 2, state: "done", verdict: "approve", started_at: "2026-01-01T10:06:00Z", ended_at: "2026-01-01T10:07:20Z", is_summarizing: false, findings: [] }]
const LANDED: ThreadWorkspace = {
  ...OPEN, state: "landed", path: null, last_land: { ok: true, commit: "abc1234def", reason: null, detail: null },
}

const openAgentWindow = vi.fn()

let threadCount = 0

/** Render the controls of a fresh thread whose workspace reads as `workspace`; the visible state once read. */
async function renderControls(workspace: ThreadWorkspace | null, onToggleDiff = () => {}) {
  threadCount += 1
  const state: ThreadWorkspaceState = { workspace, preview: null }
  api.readThreadWorkspace.mockResolvedValue(state)
  api.readThreadWorkspaceChanges.mockImplementation(sharedWorkspaceRead(api.readThreadWorkspace))
  const threadId = `t${threadCount}`
  const view = render(
    <AgentWindowContext.Provider value={openAgentWindow}><ThreadWorkspaceControls threadId={threadId} onToggleDiff={onToggleDiff} /></AgentWindowContext.Provider>,
  )
  await vi.waitFor(() => expect(threadWorkspaceResource(threadId).get()).toEqual(state))
  if (workspace) await screen.findByRole("button", { name: /^Workspace / })
  return view
}

/** Each step as its line reads: name, note, time. */
const stepLines = () => screen.getAllByRole("listitem").filter((item) => item.hasAttribute("data-state"))
  .map((item) => [item.dataset.state, ...[...(item.querySelector("[aria-expanded]") ?? item.querySelector("p"))!.children].map((part) => part.textContent)].filter(Boolean).join(" | "))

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
  it("offers only the diff's key for a thread without a workspace", async () => {
    const onToggleDiff = vi.fn()
    const { container } = await renderControls(null, onToggleDiff)
    expect(container).toBeEmptyDOMElement()
    fireEvent.keyDown(document.body, { key: "d" })
    expect(onToggleDiff).toHaveBeenCalledOnce()
  })

  it.each<{ name: string; workspace: ThreadWorkspace; label: string; details: string[] }>([
    { name: "open", workspace: OPEN, label: "open", details: ["ws/session → master"] },
    { name: "open and behind", workspace: { ...OPEN, behind: 3 }, label: "3 behind", details: ["3 commits behind master"] },
    { name: "released", workspace: { ...OPEN, state: "released", path: null }, label: "parked", details: ["Its folder was freed. The next message continues on this branch."] },
  ])("$name shows $label and no step yet", async ({ workspace, label, details }) => {
    await renderControls(workspace)
    expect(screen.getByRole("button", { name: `Workspace ws/session: ${label}` })).toBeInTheDocument()
    openDetails()
    const shownDetails = await screen.findByRole("dialog", { name: "Workspace" })
    expect(screen.queryByRole("list", { name: "Steps" })).not.toBeInTheDocument()
    for (const text of details) expect(shownDetails).toHaveTextContent(text)
  })

  it("does not call a merge with nothing to merge failed", async () => {
    await renderControls({ ...OPEN, last_land: { ok: false, commit: null, reason: "empty", detail: null } })
    expect(screen.getByRole("button", { name: "Workspace ws/session: open" })).toBeInTheDocument()
  })

  it.each<{ name: string; workspace: Partial<ThreadWorkspace>; steps: string[]; details?: string[] }>([
    {
      name: "reviewing", steps: ["running | Review", "waiting | Merge"],
      workspace: { state: "reviewing", review_rounds: [{ number: 1, state: "running", verdict: null, started_at: null, ended_at: null, is_summarizing: false, findings: [] }] },
    },
    {
      name: "changes requested, no fix reported", workspace: { review_rounds: [{ ...FIXED[0], fix: null, fixed_at: null }] },
      steps: ["done | Review | 1 high, 1 medium | 3:07", "waiting | Fix", "waiting | Review", "waiting | Merge"],
    },
    {
      name: "review failed", steps: ["failed | Review | Could not run | 3:07", "waiting | Merge"], details: ["The reviewer gave no verdict"],
      workspace: { review_rounds: [{ number: 1, state: "failed", failure: "The reviewer gave no verdict", verdict: null, started_at: FIXED[0].started_at, ended_at: FIXED[0].ended_at, is_summarizing: false, findings: [] }] },
    },
    {
      name: "merge scheduled", workspace: { review_rounds: FIXED, follow_up: { kind: "merge", attempt: null, max_attempts: 2, waits_for: [] } },
      steps: ["done | Review | 1 high, 1 medium | 3:07", "done | Fix | 1 fixed, 1 rejected | 2:00", "done | Review | Approved | 1:20", "waiting | Merge | Starts after this turn"],
    },
    {
      name: "merged over changes no fix was reported for", workspace: { ...LANDED, review_rounds: [{ ...FIXED[0], fix: null, fixed_at: null }] },
      steps: ["done | Review | 1 high, 1 medium | 3:07", "done | Fix", "done | Merge | abc1234"],
    },
    { name: "merging", workspace: { state: "landing" }, steps: ["merging | Merge | Starting"] },
    {
      name: "conflict from bringing the target in", workspace: { state: "conflict", conflict: { files: ["src/a.py", "src/b.ts"], target: "master" } },
      steps: ["waiting | Merge | Conflicts with the target"],
    },
    {
      name: "merge failed on a conflict", workspace: { state: "conflict", conflict: { files: ["src/a.py", "src/b.ts"], target: "master" }, last_land: { ok: false, commit: null, reason: "conflict", detail: null } },
      steps: ["failed | Merge | Conflicts in 2 files"], details: ["src/a.py", "src/b.ts"],
    },
    {
      name: "failed merge", workspace: { last_land: { ok: false, commit: null, reason: "gates", detail: "pytest: 2 failed" } },
      steps: ["failed | Merge | The gates failed"], details: ["pytest: 2 failed"],
    },
    {
      name: "fix of a failed merge", workspace: { last_land: { ok: false, commit: null, reason: "gates", detail: null }, follow_up: { kind: "fix", attempt: 1, max_attempts: 2, waits_for: [] } },
      steps: ["running | Merge | Agent fixes it, attempt 1 of 2"],
    },
    {
      name: "fix on a server that sends no limit", workspace: { follow_up: { kind: "fix", attempt: 1, waits_for: [] } as unknown as ThreadWorkspace["follow_up"] },
      steps: ["running | Merge | Agent fixes it, attempt 1"],
    },
    { name: "merged", workspace: LANDED, steps: ["done | Merge | abc1234"] },
    { name: "full run running", workspace: { ...LANDED, full_run: { state: "running", failing: null, fix_task: null } }, steps: ["done | Merge | abc1234", "merging | Full run"] },
    { name: "full run passed", workspace: { ...LANDED, full_run: { state: "passed", failing: null, fix_task: null } }, steps: ["done | Merge | abc1234", "done | Full run | Everything passed"] },
    {
      name: "full run broken", workspace: { ...LANDED, full_run: { state: "error", failing: "no worktree", fix_task: null } },
      steps: ["done | Merge | abc1234", "failed | Full run | Could not run"], details: ["no worktree"],
    },
  ])("shows the way to the target as steps: $name", async ({ workspace, steps, details = [] }) => {
    await renderControls({ ...OPEN, ...workspace })
    openDetails()
    const shownDetails = await screen.findByRole("dialog", { name: "Workspace" })
    expect(stepLines()).toEqual(steps)
    for (const text of details) expect(shownDetails).toHaveTextContent(text)
  })

  it("lists the files of a conflict the agent resolves on a click", async () => {
    await renderControls({ ...OPEN, state: "conflict", conflict: { files: ["src/a.py"], target: "master" } })
    openDetails()
    const step = await screen.findByRole("button", { name: /Conflicts with the target/ })
    expect(screen.queryByText("src/a.py")).toBeNull()
    fireEvent.click(step)
    expect(screen.getByText("src/a.py")).toBeInTheDocument()
  })

  it("says in the merge step what a merge left on the branch", async () => {
    await renderControls({ ...LANDED, last_land: { ok: true, commit: "abc1234def", reason: null, detail: "it holds work that did not land" } })
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: /Merge.*See details/ }))
    expect(screen.getByText("it holds work that did not land")).toBeInTheDocument()
  })

  it("opens a review with its fix and fades all but the finding pointed at and its fix", async () => {
    await renderControls({ ...OPEN, review_rounds: FIXED })
    openDetails()
    expect(screen.queryByText("One dialog bug.")).not.toBeInTheDocument()
    fireEvent.click(await screen.findByRole("button", { name: /Fix.*1 fixed/ }))
    for (const text of ["One dialog bug.", "The dialog waits.", "Typo in header"]) expect(screen.getByText(text)).toBeInTheDocument()
    const item = (text: string) => screen.getByText(text).closest("[data-finding]")!
    const faint = () => ["The dialog closes too early", "Typo in header", "It waits for the save", "The name is right"].filter((text) => item(text).hasAttribute("data-faint"))
    expect(faint()).toEqual([])
    fireEvent.mouseEnter(item("It waits for the save"))
    expect(faint()).toEqual(["Typo in header", "The name is right"])
    fireEvent.mouseLeave(item("It waits for the save"))
    fireEvent.mouseEnter(item("Typo in header"))
    expect(faint()).toEqual(["The dialog closes too early", "It waits for the save"])
  })

  it("shows a finding the agent left open as open in the fix step, neither rejected nor fixed", async () => {
    const [round] = FIXED
    const leftOpen = { ...round.findings[0], answer: "left_open" as const, note: "Needs a new dependency" }
    await renderControls({ ...OPEN, review_rounds: [{ ...round, findings: [leftOpen] }] })
    openDetails()
    const fixLine = await screen.findByRole("button", { name: /^Fix/ })
    expect(fixLine).toHaveTextContent(/^Fix1 open2:00$/)
    fireEvent.click(fixLine)
    expect(screen.getByText("Needs a new dependency", { exact: false }).closest("[data-finding]")).toHaveTextContent(/^Left open: Needs a new dependency$/)
  })

  const [firstRound] = FIXED
  const REJECTED = { ...firstRound.findings[0], severity: SEVERITIES[0], answer: "rejected" as const, note: "The save is instant" }
  const KEPT_OPEN = { ...REJECTED, answer: null, note: null, kept_open_because: "A slow disk delays it" }

  it.each<{ name: string; finding: Partial<typeof firstRound.findings[number]>; workspace?: ThreadWorkspace; needsDecision: boolean; decision: string | null }>([
    { name: "kept open", finding: {}, needsDecision: false, decision: null },
    { name: "disputed", finding: { is_disputed: true }, needsDecision: true, decision: null },
    { name: "disputed, but merged", finding: { is_disputed: true }, workspace: LANDED, needsDecision: false, decision: null },
    { name: "to be fixed", finding: { ruling: { must_fix: true, reason: "Users lose text" } }, needsDecision: false, decision: "You decided to fix it: Users lose text" },
    { name: "waived", finding: { ruling: { must_fix: false, reason: "Rare enough" } }, needsDecision: false, decision: "You decided not to fix it: Rare enough" },
  ])("shows how a carried-over finding stands: $name", async ({ finding, workspace = OPEN, needsDecision, decision }) => {
    const carriedOver = { ...KEPT_OPEN, ...finding }
    await renderControls({
      ...workspace,
      review_rounds: [{ ...firstRound, findings: [REJECTED] }, { ...firstRound, number: 2, summary: null, findings: [carriedOver], fix: null, fixed_at: null }],
    })
    openDetails()
    await screen.findByRole("dialog", { name: "Workspace" })
    const reviewLine = screen.getAllByRole("button", { name: /^Review.*3:07/ })[1]
    expect(reviewLine.textContent?.includes("needs your decision")).toBe(needsDecision)
    fireEvent.click(reviewLine)
    const entry = screen.getByText("The dialog closes too early").closest("[data-finding]")!
    expect(entry).toHaveTextContent("Still open for the reviewer: A slow disk delays it")
    expect(entry.textContent?.includes("Needs your decision")).toBe(needsDecision)
    expect(entry.textContent?.match(/You decided.*/)?.[0] ?? null).toBe(decision)
  })

  it("links a carried-over finding to its rejection in the round before", async () => {
    await renderControls({
      ...OPEN,
      review_rounds: [{ ...firstRound, findings: [REJECTED, firstRound.findings[1]] }, { ...firstRound, number: 2, findings: [KEPT_OPEN], fix: null, fixed_at: null }],
    })
    openDetails()
    await screen.findByRole("dialog", { name: "Workspace" })
    for (const line of screen.getAllByRole("button", { name: /^Review.*3:07/ })) fireEvent.click(line)
    const item = (text: string) => screen.getByText(text, { exact: false }).closest("[data-finding]")!
    fireEvent.mouseEnter(item("A slow disk delays it"))
    expect(item("The save is instant")).not.toHaveAttribute("data-faint")
    expect(item("The name is right")).toHaveAttribute("data-faint")
  })

  it("shows a finding's whole text and path on a click", async () => {
    await renderControls({ ...OPEN, review_rounds: FIXED })
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: /Review.*1 high/ }))
    const finding = screen.getByText("The dialog closes too early").closest("[data-finding]")!
    expect(finding).toHaveTextContent(/^Problem: The dialog closes too early\s*Implication: Input is lost$/)
    fireEvent.click(screen.getByText("The dialog closes too early"))
    expect(finding).toHaveTextContent(/The dialog calls close before the save ended\s*src\/app\/page.tsx:32$/)
    fireEvent.click(screen.getByRole("button", { name: "Details of finding 1" }))
    expect(finding).toHaveTextContent(/Input is lost$/)
    fireEvent.click(screen.getByRole("button", { name: "Details of finding 2" }))
    expect(screen.getByText("Typo in header").closest("[data-finding]")).toHaveTextContent(/^Typo in header\s*src\/app\/page.tsx$/)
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
    expect(details.textContent?.includes("Uncommitted changes in the worktree")).toBe(workspace.has_uncommitted_changes && workspace.state === "open")
  })

  it.each<{ name: string; workspace: Partial<ThreadWorkspace>; look: string[] }>([
    { name: "reviewing", workspace: { state: "reviewing" }, look: ["text-warning", "animate-pulse"] },
    { name: "merging", workspace: { state: "landing" }, look: ["text-warning", "animate-pulse"] },
    { name: "merging with uncommitted changes", workspace: { state: "landing", has_uncommitted_changes: true }, look: ["text-warning", "animate-pulse"] },
    { name: "merge scheduled", workspace: { follow_up: { kind: "merge", attempt: 0, max_attempts: 2, waits_for: [] } }, look: ["text-warning", "animate-pulse"] },
    { name: "uncommitted only", workspace: { has_uncommitted_changes: true }, look: ["text-warning"] },
    { name: "conflict", workspace: { state: "conflict", has_uncommitted_changes: true }, look: ["text-danger"] },
    { name: "merged, its full run going", workspace: { ...LANDED, full_run: { state: "running", failing: null, fix_task: null } }, look: [] },
  ])("pulses yellow only while a review runs or a merge is due: $name", async ({ workspace, look }) => {
    await renderControls({ ...OPEN, ...workspace })
    const icon = screen.getByRole("button", { name: /^Workspace / }).querySelector("svg")!
    expect(["text-warning", "text-danger", "animate-pulse"].filter((name) => icon.classList.contains(name))).toEqual(look)
  })

  it("shows the session's place by its live summary", async () => {
    const threadId = `t${threadCount + 1}`
    backend.threads.set(threadId, { summary: threadSummary(threadId, { isReadOnly: true }), items: [] })
    await renderControls(OPEN)
    socket()
    expect(await screen.findByText("Read-only")).toBeInTheDocument()
    openDetails()
    expect(await screen.findByRole("dialog", { name: "Workspace" })).toHaveTextContent("the next message takes the agent back into the worktree")

    moveThread(threadId, false)
    await vi.waitFor(() => expect(screen.queryByText("Read-only")).not.toBeInTheDocument())
  })

  it("keeps the icon a pulsing branch during a merge and draws the merge step's arc by the usual time of the gates", async () => {
    const gate_progress = {
      gates: ["bash factory/gates.sh lint", "npm test"], finished: 1, started_at: "2026-01-01T00:00:00Z", usual_ms: [60_000, 540_000], took_ms: [65_000, null],
      tests: { done: 30, total: 60, unit: "tests" }, status: null,
    }
    await renderControls({ ...OPEN, state: "landing", gate_progress })
    const icon = screen.getByRole("button", { name: /^Workspace / })
    expect(icon.querySelector("[data-share]")).toBeNull()
    expect(icon.querySelector("svg")).toHaveClass("animate-pulse")
    openDetails()
    const line = await screen.findByRole("button", { name: /Merge.*30 of 60 tests.*~5 min/ })
    expect(screen.getByRole("dialog", { name: "Workspace" }).querySelector("[data-share]")).toHaveAttribute("data-share", "55")
    fireEvent.click(line)
    expect(screen.getByRole("list", { name: "Checks" })).toHaveTextContent("gates.sh lint1:05npm test30 of 60 tests")
    expect(screen.getByRole("progressbar", { name: "npm test" })).toHaveAttribute("aria-valuenow", "50")
  })

  it.each<{ kind: "merge" | "fix"; attempt: number | null }>([
    { kind: "merge", attempt: null },
    { kind: "fix", attempt: 1 },
  ])("names the sessions a pending $kind waits for", async ({ kind, attempt }) => {
    const shownThreadId = `t${threadCount + 1}`
    await renderControls({
      ...OPEN,
      follow_up: {
        kind, attempt, max_attempts: 2, waits_for: [
          { thread_id: shownThreadId, title: "Build the form", is_side_question: false },
          { thread_id: "fork", title: "Try another form", is_side_question: false },
          { thread_id: "side", title: null, is_side_question: true },
        ],
      },
    })
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: /Merge/, expanded: false }))
    const names = within(screen.getByRole("list", { name: "Waits for" })).getAllByRole("listitem").map((item) => item.textContent)
    expect(names).toEqual(["This session", "Try another form", "Untitled session (side question)"])
  })

  it("tries a failed merge again and says why the backend refuses", async () => {
    api.retryThreadWorkspace.mockRejectedValueOnce(new ApiError("Landing already in flight", 409, "refused"))
    await renderControls({ ...OPEN, last_land: { ok: false, commit: null, reason: "gates", detail: null } })
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: "Try the merge again" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Merge refused: Landing already in flight")
    api.retryThreadWorkspace.mockResolvedValue({ workspace: { ...OPEN, state: "landing" }, preview: null })
    fireEvent.click(screen.getByRole("button", { name: "Try the merge again" }))
    await vi.waitFor(() => expect(stepLines()).toEqual(["merging | Merge | Starting"]))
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

  it("opens the diff by its key with the details closed, but not from a text field or behind a dialog", async () => {
    const onDiff = vi.fn()
    await renderControls(OPEN, onDiff)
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

  it("offers the diff key of a landed workspace, for the checkout it works in", async () => {
    const onDiff = vi.fn()
    await renderControls(LANDED, onDiff)
    fireEvent.keyDown(document.body, { key: "d" })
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
