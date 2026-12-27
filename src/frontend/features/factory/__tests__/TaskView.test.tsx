// Tests of a task's screen with the factory calls and the task list stubbed: the commands offered, what is read again, the diff review and the panes.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import type { ListedTask } from "agent-factory/answers"
import type { FactoryPreview, FactoryTaskAction, FactoryTaskState, FactoryTimeline, FactoryTimelineEntry } from "@/lib/domain/factory"
import { NOTICE_REST_MS } from "@/lib/client"
import { RUNNING_FALLBACK_MS } from "@/hooks/useFactoryNotices"
import { sendNotice, stubNoticeSocket } from "@/__tests__/fakeNoticeSocket"
import { factoryTask } from "./factoryTask"

const core = vi.hoisted(() => ({
  command: vi.fn<(action: string, id: string) => Promise<unknown>>(),
  message: vi.fn<(id: string, text: string) => Promise<unknown>>(),
  diff: vi.fn<(id: string) => Promise<string>>(),
  timeline: vi.fn<(id: string, since: number) => Promise<FactoryTimeline>>(),
  /** The `lastMessage` only the task's detail has. */
  lastMessage: null as string | null,
}))
const api = vi.hoisted(() => ({
  callFactory: vi.fn(async (action: string, params: Record<string, unknown>) => {
    const id = params.id as string
    if (action === "tasks.message") return core.message(id, params.text as string)
    if (action === "tasks.timeline") return core.timeline(id, params.since as number)
    if (["tasks.retry", "tasks.cancel"].includes(action)) return core.command(action, id)
    throw new Error(`unexpected ${action}`)
  }),
  getFactoryTaskDiff: vi.fn(async (id: string, _since: string) => {
    const diff = await core.diff(id)
    return { base: "abc", diff, files: [...diff.matchAll(/^\+\+\+ b\/(.+)$/gm)].map(([, path]) => ({ path, added: 1, removed: 1 })) }
  }),
  postTaskQuestion: vi.fn(async () => ({ threadId: "question" })),
  getFactoryPreview: vi.fn<(id: string) => Promise<FactoryPreview | null>>(),
  fetchLegacySessionItems: vi.fn(async () => ({ items: [], complete: true })),
  startFactoryPreview: vi.fn(),
  stopFactoryPreview: vi.fn(),
}))
/** What the mocked task store answers: the opened task, its row and detail in one. */
const store = vi.hoisted(() => ({
  task: undefined as ListedTask | undefined,
  listedRepos: [] as string[],
  refresh: vi.fn(async () => {}),
}))

vi.mock("@/features/editor/FilePanel", () => ({ useFreePanelFront: () => () => {} }))
vi.mock("@/lib/client/api", () => api)
vi.mock("@/features/factory/useFactoryTasks", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/features/factory/useFactoryTasks")>(),
  useFactoryTasks: (repo: string) => {
    store.listedRepos.push(repo)
    return { tasks: [], error: null, refresh: store.refresh }
  },
  useOpenedTask: () => ({ task: store.task, detail: store.task && { ...store.task, lastMessage: core.lastMessage }, error: null }),
}))
vi.mock("@/features/factory/TaskSession", () => ({ TaskSession: () => <div data-testid="task-session" /> }))
vi.mock("@/features/factory/AgentPanel", () => ({
  AgentPanel: ({ entries, canMessage }: { entries: readonly FactoryTimelineEntry[]; canMessage: boolean }) =>
    <div data-testid="agent-panel" data-can-message={String(canMessage)}>{entries.length} entries</div>,
}))

/** Shows what the ask card is given; its own behaviour is `ThreadAsk`'s test. */
vi.mock("@/features/pi/ThreadAsk", () => ({
  ThreadAsk: ({ passage, open, onClose }: { passage: { text: string; document: { name: string }; lines: unknown }; open: () => void; onClose: () => void }) => (
    <div data-testid="ask">
      <p>{JSON.stringify([passage.document.name, passage.lines, passage.text])}</p>
      <button type="button" onClick={open}>open</button>
      <button type="button" onClick={onClose}>close</button>
    </div>
  ),
}))

import { TaskView } from "@/features/factory/TaskView"
import { shownState } from "@/features/factory/states"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use

/** What the core lists as `actions` for a task in each state, as the fixture's server answers. */
const CORE_ACTIONS: Record<FactoryTaskState | "none", FactoryTaskAction[]> = {
  none: ["tasks.cancel", "tasks.remove"],
  running: ["tasks.cancel", "tasks.message"],
  merging: ["tasks.cancel"],
  waiting_answer: ["tasks.message", "tasks.cancel"],
  blocked: ["tasks.retry", "tasks.cancel", "tasks.remove", "tasks.message"],
  reviewing: ["tasks.cancel"],
  done: ["tasks.remove", "tasks.message"],
  cancelled: ["tasks.retry", "tasks.remove", "tasks.message"],
}

function task(state: FactoryTaskState | null, overrides: Partial<ListedTask> = {}): ListedTask {
  return factoryTask("t1", {
    repo: "/home/u/git/demo", branch: "factory/fix-header", title: "Fix the header",
    state, round: state === null ? null : 2, at: state === null ? null : "2025-01-01T00:01:00Z", running: state === "running" || state === "merging",
    actions: CORE_ACTIONS[state ?? "none"],
    ...overrides,
  })
}

const DIFF = (name: string) => `diff --git a/${name} b/${name}\n--- a/${name}\n+++ b/${name}\n@@ -1 +1 @@\n-old\n+new\n`
const ROUND: FactoryTimelineEntry = { at: "", kind: "round", data: { round: 1, trigger: "start" } }
const GATE: FactoryTimelineEntry = { at: "", kind: "gate", data: { round: 1, phase: "gates", argv: ["check"], exitCode: 0, killed: false, durationMs: 1, outputTail: "" } }

function view() {
  return <TaskView repo="/home/u/git/demo" taskId="t1" onBack={vi.fn()} />
}

/** Renders the task view on its Changes pane (it opens on the session). */
function renderView() {
  const result = render(view())
  const tab = screen.queryByRole("tab", { name: "Changes" })
  if (tab) fireEvent.click(tab)
  return result
}

/** News of the task's session, once the reads before it have rested; needs a faked `Date`. */
function notifySession() {
  vi.advanceTimersByTime(NOTICE_REST_MS)
  act(() => sendNotice([`session:${store.task!.sessionId}`]))
}

const buttons = () => screen.queryAllByRole("button").map((button) => button.textContent).filter((label) => ["Retry", "Cancel"].includes(label ?? ""))

beforeEach(() => {
  stubNoticeSocket()
  store.task = undefined
  store.listedRepos = []
  store.refresh.mockClear()
  core.lastMessage = null
  api.callFactory.mockClear()
  core.command.mockReset().mockResolvedValue({})
  core.diff.mockReset().mockResolvedValue("")
  core.timeline.mockReset().mockResolvedValue({ entries: [], next: 0 })
  api.getFactoryPreview.mockReset().mockResolvedValue(null)
  core.message.mockReset().mockResolvedValue({})
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
  })
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  window.getSelection()?.removeAllRanges()
  delete (Range.prototype as Partial<Range>).getBoundingClientRect
  vi.unstubAllGlobals()
})

describe("TaskView", () => {
  it("keeps the repo's task list read and shows a loading state until it has the task", async () => {
    renderView()

    expect(store.listedRepos).toContain("/home/u/git/demo")
    expect(screen.getByText("Loading task")).toBeTruthy()
    expect(screen.queryByTestId("agent-panel")).toBeNull()
    // The timeline is read by the task's id, from the start
    await waitFor(() => expect(core.timeline).toHaveBeenCalledWith("t1", 0))
  })

  it("shows title, state, round and branch", async () => {
    store.task = task("running")
    renderView()
    expect(screen.getByRole("heading", { name: "Fix the header" })).toBeTruthy()
    expect(screen.getByLabelText("Task state").textContent).toBe("Working · round 2 · factory/fix-header")
    await waitFor(() => expect(screen.getByText("No changes")).toBeTruthy())
  })

  it("compares with the target branch, or with the session start on request; a merged task offers no choice", async () => {
    store.task = task("running")
    const { unmount } = renderView()
    await waitFor(() => expect(api.getFactoryTaskDiff).toHaveBeenLastCalledWith("t1", "target"))
    fireEvent.click(screen.getByRole("button", { name: "Session start" }))
    await waitFor(() => expect(api.getFactoryTaskDiff).toHaveBeenLastCalledWith("t1", "session"))
    unmount()

    store.task = { ...task("done"), merged: "abc" }
    renderView()
    await waitFor(() => expect(api.getFactoryTaskDiff).toHaveBeenLastCalledWith("t1", "target"))
    expect(screen.queryByRole("button", { name: "Session start" })).toBeNull()
  })

  it("labels the Changes tree with the task's branch, not its worktree", async () => {
    store.task = task("running")
    core.diff.mockResolvedValue(DIFF("a.ts"))
    renderView()
    await waitFor(() => expect(screen.getByLabelText("Changes in fix-header")).toBeTruthy())
    expect(screen.queryByLabelText("Changes in t1")).toBeNull()
  })

  it("retries a blocked or cancelled task", async () => {
    store.task = task("blocked")
    const first = renderView()
    expect(buttons()).toEqual(["Retry", "Cancel"])
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    await waitFor(() => expect(core.command).toHaveBeenCalledWith("tasks.retry", "t1"))
    first.unmount()

    store.task = task("cancelled")
    renderView()
    expect(buttons()).toEqual(["Retry"])
  })

  it("cancels a running or merging task after a confirmation", async () => {
    store.task = task("merging")
    const first = renderView()
    expect(buttons()).toEqual(["Cancel"])
    first.unmount()

    store.task = task("running")
    renderView()
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    expect(core.command).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Yes" }))

    await waitFor(() => expect(core.command).toHaveBeenCalledWith("tasks.cancel", "t1"))
    await waitFor(() => expect(screen.getByRole("button", { name: "Cancel" })).toBeTruthy())
  })

  it("offers nothing for a finished task, and shows why a command failed", async () => {
    store.task = task("done")
    const first = renderView()
    expect(buttons()).toEqual([])
    first.unmount()

    core.command.mockRejectedValue(new Error("the runner of task t1 is still ending, try again in a few seconds"))
    store.task = task("blocked")
    renderView()
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("the runner of task t1 is still ending, try again in a few seconds"))
  })

  it("shows a task without a factory state as starting, with the core's commands, without a diff read or a message box", async () => {
    store.task = task(null)
    renderView()

    expect(shownState(store.task)).toBe("starting")
    expect(screen.getByLabelText("Task state").textContent).toBe("Launching session · factory/fix-header")
    expect(buttons()).toEqual(["Cancel"])
    expect(screen.getByTestId("agent-panel").dataset.canMessage).toBe("false")
    await waitFor(() => expect(screen.getByText("No changes")).toBeTruthy())
    expect(core.diff).not.toHaveBeenCalled()
  })

  it("shows a task the core reports interrupted as such and offers retry and cancel", () => {
    store.task = task("running", { running: false, interrupted: true, actions: ["tasks.retry", "tasks.cancel", "tasks.message"] })
    renderView()

    expect(screen.getByLabelText("Task state").textContent).toBe("Interrupted · round 2 · factory/fix-header")
    expect(buttons()).toEqual(["Retry", "Cancel"])
  })

  it("offers what the core lists whatever the state, and no message the core does not accept", () => {
    store.task = task("running", { actions: ["tasks.retry"] })
    renderView()
    expect(buttons()).toEqual(["Retry"])
    expect(screen.getByTestId("agent-panel").dataset.canMessage).toBe("false")
  })

  it("lets the user message the coder unless the task merges", () => {
    store.task = task("running")
    const first = renderView()
    expect(screen.getByTestId("agent-panel").dataset.canMessage).toBe("true")
    first.unmount()

    store.task = task("merging")
    renderView()
    expect(screen.getByTestId("agent-panel").dataset.canMessage).toBe("false")
  })

  it("reads the timeline on from its cursor on news of the session, and the diff again when the timeline grew", async () => {
    vi.useFakeTimers({ toFake: ["Date"] })
    store.task = task("blocked")
    core.timeline.mockResolvedValueOnce({ entries: [ROUND], next: 100 })
    core.diff.mockResolvedValue(DIFF("a.ts"))
    const rendered = renderView()
    await waitFor(() => expect(screen.getByTestId("agent-panel").textContent).toBe("1 entries"))
    await waitFor(() => expect(screen.getByLabelText("Diff for a.ts")).toBeTruthy())
    expect(core.timeline).toHaveBeenCalledTimes(1)
    const diffReads = core.diff.mock.calls.length

    // The list answered the task moved: its session's own notice reads the timeline, not the row
    store.task = { ...store.task!, usage: { input: 1, output: 2, cacheRead: 0, cacheWrite: 0, cost: 0.1 } }
    rendered.rerender(view())
    expect(core.timeline).toHaveBeenCalledTimes(1)

    // News without a new entry: the timeline is read, the diff stays
    core.timeline.mockResolvedValueOnce({ entries: [], next: 100 })
    notifySession()
    await waitFor(() => expect(core.timeline).toHaveBeenLastCalledWith("t1", 100))
    expect(core.diff).toHaveBeenCalledTimes(diffReads)

    // A gate ran: the timeline grows and the diff follows
    core.timeline.mockResolvedValueOnce({ entries: [GATE], next: 200 })
    core.diff.mockResolvedValue(DIFF("a.ts") + DIFF("b.ts"))
    notifySession()
    await waitFor(() => expect(screen.getByTestId("agent-panel").textContent).toBe("2 entries"))
    await waitFor(() => expect(screen.getByLabelText("Diff for b.ts")).toBeTruthy())
    expect(core.diff).toHaveBeenCalledTimes(diffReads + 1)
  })

  it("shows the preview on demand instead of the diff", async () => {
    store.task = task("blocked")
    renderView()
    expect(api.getFactoryPreview).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole("tab", { name: "Preview" }))
    await waitFor(() => expect(screen.getByRole("button", { name: "Start preview" })).toBeTruthy())
    expect(api.getFactoryPreview).toHaveBeenCalledWith("t1")
  })
})

/** Selects the diff line showing `text` and comments `comment` on it, as the user does. */
async function comment(text: string, note: string) {
  await select(text)
  fireEvent.click(screen.getByRole("button", { name: "Comment on selection" }))
  const editor = screen.getByLabelText(/^Note on /)
  fireEvent.change(editor, { target: { value: note } })
  fireEvent.keyDown(editor, { key: "Enter" })
}

async function select(text: string, from = 0) {
  const code = await within(screen.getByLabelText("Diff")).findByText(text)
  const range = document.createRange()
  range.selectNodeContents(code)
  if (from > 0) range.setStart(code.firstChild!, from)
  const selection = window.getSelection()!
  selection.removeAllRanges()
  selection.addRange(range)
  fireEvent(document, new Event("selectionchange"))
}

const sendReview = () => screen.queryByRole("button", { name: /^Send review/ })

/** The message of a review with one comment on the line `new` of `DIFF`. */
const reviewMessage = (location: string, note: string) => [
  "Address each review note using its quoted diff context.",
  `1. ${location}\n\`\`\`diff\n-old\n+new\n\`\`\`\nSelected code:\n\`\`\`\nnew\n\`\`\`\n${note}`,
].join("\n\n")

describe("TaskView review", () => {
  beforeEach(() => {
    Object.defineProperty(Range.prototype, "getBoundingClientRect", { configurable: true, value: () => ({ left: 100, bottom: 100, height: 10 }) })
    core.diff.mockResolvedValue(DIFF("a.txt"))
  })

  it("shows a comment under its line and sends all pending comments as one message, then clears them", async () => {
    store.task = task("blocked")
    renderView()
    expect(sendReview()).toBeNull()
    await comment("new", "Use a constant")
    expect(within(screen.getByLabelText("Diff")).getByText("Use a constant")).toBeTruthy()
    expect(sendReview()?.textContent).toBe("Send review 1")

    fireEvent.click(sendReview()!)
    await waitFor(() => expect(sendReview()).toBeNull())
    expect(core.message).toHaveBeenCalledWith("t1", reviewMessage("`a.txt:1`", "Use a constant"))
    expect(screen.queryByText("Use a constant")).toBeNull()
    expect(store.refresh).toHaveBeenCalled()
  })

  it("asks about selected code in a thread of the task, without a comment to the coder", async () => {
    store.task = task("blocked")
    renderView()
    // From inside the word: the whole word is asked about
    await select("new", 1)
    fireEvent.click(screen.getByRole("button", { name: "Ask about selection" }))

    const card = within(screen.getByTestId("ask"))
    const [name, lines, text] = JSON.parse(card.getByText(/^\[/).textContent!) as [string, unknown, string]
    expect(name).toContain(`a.txt in the changes of the task "${store.task.title}" (branch ${store.task.branch}`)
    expect([lines, text]).toEqual([{ start: 1, end: 1 }, "new"])
    expect(screen.queryByRole("button", { name: "Comment on selection" })).toBeNull()
    fireEvent.click(card.getByText("open"))
    expect(api.postTaskQuestion).toHaveBeenCalledWith("t1")
    fireEvent.click(card.getByText("close"))
    expect(screen.queryByTestId("ask")).toBeNull()
    expect(sendReview()).toBeNull()
  })

  it("does not send stored comments before the diff was read when the task arrives after the mount", async () => {
    store.task = task("blocked")
    const first = renderView()
    await comment("new", "Wait for the diff")
    first.unmount()

    store.task = undefined
    core.diff.mockReturnValue(new Promise(() => {}))
    const reopened = renderView()
    store.task = task("blocked")
    reopened.rerender(view())
    fireEvent.click(screen.getByRole("tab", { name: "Changes" }))

    expect(sendReview()).toBeDisabled()
    expect(screen.queryByText("No changes")).toBeNull()
  })

  it("keeps the comments and shows the error when the send fails", async () => {
    core.message.mockRejectedValue(new Error("task t1 is merging, send the message when the merge has ended"))
    store.task = task("blocked")
    renderView()
    await comment("new", "Rename it")
    fireEvent.click(sendReview()!)
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("task t1 is merging, send the message when the merge has ended"))
    expect(sendReview()?.textContent).toBe("Send review 1")
    expect(screen.getByText("Rename it")).toBeTruthy()
  })

  it("does not send while the task merges", async () => {
    store.task = task("merging")
    renderView()
    await comment("new", "Later")
    expect(sendReview()).toBeDisabled()
    fireEvent.click(sendReview()!)
    expect(core.message).not.toHaveBeenCalled()
  })

  it("keeps a task's comments across leaving and reopening it, and sends one whose line left the diff with its quoted line", async () => {
    store.task = task("blocked")
    const first = renderView()
    await comment("new", "Keep this")
    first.unmount()

    core.diff.mockResolvedValue(DIFF("b.txt"))
    renderView()
    expect(await screen.findByText("a.txt · no longer in diff")).toBeTruthy()
    expect(screen.getByText("Keep this")).toBeTruthy()
    fireEvent.click(sendReview()!)
    await waitFor(() => expect(core.message).toHaveBeenCalledWith("t1", reviewMessage("`a.txt:1` (outdated, original location)", "Keep this")))
  })

  it("reads the diff only while Changes is open or comments are pending, and sends a comment after it was left", async () => {
    vi.useFakeTimers({ toFake: ["Date"] })
    store.task = task("blocked")
    render(view())
    await act(async () => {})
    const growTimeline = async (entryCount: number) => {
      core.timeline.mockResolvedValueOnce({ entries: [GATE], next: entryCount })
      notifySession()
      await waitFor(() => expect(screen.getByTestId("agent-panel").textContent).toBe(`${entryCount} entries`))
    }
    const openPane = (name: string) => fireEvent.click(screen.getByRole("tab", { name }))

    await growTimeline(1)
    expect(core.diff).not.toHaveBeenCalled()

    openPane("Changes")
    await comment("new", "Still here")
    expect(core.diff).toHaveBeenCalledTimes(1)
    await growTimeline(2)
    await waitFor(() => expect(core.diff).toHaveBeenCalledTimes(2))

    openPane("Session")
    openPane("Changes")
    openPane("Session")
    expect(core.diff).toHaveBeenCalledTimes(2)
    await growTimeline(3)
    await waitFor(() => expect(core.diff).toHaveBeenCalledTimes(3))

    fireEvent.click(sendReview()!)
    await waitFor(() => expect(core.message).toHaveBeenCalledWith("t1", reviewMessage("`a.txt:1`", "Still here")))
  })

  it("reads the diff for a stored comment on the session pane and sends it at its location", async () => {
    store.task = task("blocked")
    const first = renderView()
    await comment("new", "From before")
    first.unmount()

    const read = Promise.withResolvers<string>()
    core.diff.mockClear().mockReturnValue(read.promise)
    render(view())
    expect(sendReview()).toBeDisabled()
    read.resolve(DIFF("a.txt"))
    await waitFor(() => expect(sendReview()).not.toBeDisabled())
    expect(core.diff).toHaveBeenCalledTimes(1)

    fireEvent.click(sendReview()!)
    await waitFor(() => expect(core.message).toHaveBeenCalledWith("t1", reviewMessage("`a.txt:1`", "From before")))
  })

  it("discards the comments when the shown task finishes", async () => {
    store.task = task("blocked")
    const shown = renderView()
    await comment("new", "Too late")
    store.task = task("done")
    shown.rerender(view())
    await waitFor(() => expect(sendReview()).toBeNull())
  })
})

describe("TaskView panes", () => {
  it("reads a running task's session only while its pane is shown and reads it when the pane opens", async () => {
    vi.useFakeTimers()
    store.task = task("running", { sessionId: "s1" })
    renderView()
    await act(async () => {})
    api.fetchLegacySessionItems.mockClear()

    await act(async () => { await vi.advanceTimersByTimeAsync(2 * RUNNING_FALLBACK_MS) })
    expect(api.fetchLegacySessionItems).not.toHaveBeenCalled()

    await act(async () => { fireEvent.click(screen.getByRole("tab", { name: "Session" })) })
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(1)
  })

  it("opens on the session and offers the task's last message as the handoff once the coder rests, not the commit message after it", async () => {
    const said = (text: string): FactoryTimelineEntry => ({ at: "t", kind: "coder", data: { text } })
    store.task = task("running")
    core.timeline.mockResolvedValue({ entries: [said("## Done\nAll **fixed**"), said("feat: add the button")], next: 1 })
    const shown = render(view())
    expect(screen.getByTestId("task-session")).toBeTruthy()
    await waitFor(() => expect(screen.getByTestId("agent-panel").textContent).toBe("2 entries"))
    expect(screen.queryByRole("tab", { name: "Handoff" })).toBeNull()

    core.lastMessage = "## Done\nAll **fixed**"
    store.task = task("blocked")
    shown.rerender(view())
    fireEvent.click(await screen.findByRole("tab", { name: "Handoff" }))
    const handoff = screen.getByLabelText("Coder handoff").textContent
    expect(handoff).toContain("All fixed")
    expect(handoff).not.toContain("feat: add the button")
  })

  it("says in the handoff when its files are those since the session start", async () => {
    store.task = task("blocked")
    core.lastMessage = "Done"
    core.diff.mockResolvedValue(DIFF("a.ts"))
    render(view())
    fireEvent.click(await screen.findByRole("tab", { name: "Handoff" }))
    await waitFor(() => expect(screen.getByLabelText("Changed files").textContent).toContain("1 file changed+"))

    fireEvent.click(screen.getByRole("tab", { name: "Changes" }))
    fireEvent.click(await screen.findByRole("button", { name: "Session start" }))
    fireEvent.click(screen.getByRole("tab", { name: "Handoff" }))
    await waitFor(() => expect(screen.getByLabelText("Changed files").textContent).toContain("1 file changed since the session start"))
  })
})
