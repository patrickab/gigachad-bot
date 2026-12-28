// The scheduled tasks over a stubbed backend: the overview, a task's page, and what the user sees when something fails.
import { EditorView } from "@codemirror/view"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { useState } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import "@/components/content/markdown/MarkdownRenderer"
import type { ScheduledTask } from "@/lib/domain/schedules"
import { dropEdits } from "../TaskForm"
import { ScheduledTaskPage, ScheduledTasks } from "../ScheduledTasks"

function Tasks() {
  const [openId, setOpenId] = useState<string | null>(null)
  return <>
    <ScheduledTasks isShown shownId={openId} onOpen={setOpenId} />
    {openId && <ScheduledTaskPage isShown key={openId} taskId={openId} onCreated={(task) => setOpenId(task.id)} />}
  </>
}

const api = vi.hoisted(() => ({
  fetchScheduledTasks: vi.fn(), fetchTaskRuns: vi.fn(), fetchThread: vi.fn(), runScheduledTask: vi.fn(),
  enableScheduledTask: vi.fn(), deleteScheduledTask: vi.fn(), createScheduledTask: vi.fn(), replaceScheduledTask: vi.fn(),
}))
vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client")>(), ...api }))
vi.mock("@/features/threads/sessionCheckouts", () => ({ usePiRepositories: () => [{ path: "/git/app" }], piSessionRepository: () => undefined }))
const catalog = vi.hoisted(() => ({ harnesses: [] as unknown[] }))
vi.mock("@/features/threads/threadLists", () => ({ useHarnessCatalog: () => catalog }))
const preview = vi.hoisted(() => ({ picked: [] as string[], isPreview: false }))
vi.mock("@/hooks/usePreviewModels", () => ({
  usePreviewModels: () => ({
    runs: (model: string) => preview.isPreview && !preview.picked.includes(model) ? "mistral/deepseek" : model,
    pick: (model: string, select: () => void) => { preview.picked.push(model); select() },
  }),
}))
vi.mock("@/features/threads/threadSessions", () => ({ useSessionRows: () => ({ rows: [] }) }))

const TASK: ScheduledTask = {
  id: "task-1", title: "Report", prompt: "Report.", schedule: { cron: "0 8 * * *", biweekly: false, timezone: "Europe/Berlin" }, cwd: "/git/app",
  threadId: null, model: null, scheduleText: "Every day at 08:00", enabled: true, nextRunAt: "2030-01-01T07:00:00Z",
  lastRun: { id: "run-1", dueAt: "2029-12-31T07:00:00Z", startedAt: "2029-12-31T07:00:00Z", finishedAt: "2029-12-31T07:01:00Z", status: "failed", threadId: "thread-1", error: "no worktree free" },
}
const onOpenItem = vi.hoisted(() => vi.fn())
vi.mock("@/components/ui/snap-view/SnapContent", () => ({ useOpenItem: () => onOpenItem }))

beforeEach(() => {
  vi.resetAllMocks()
  catalog.harnesses = []
  preview.picked = []
  preview.isPreview = false
  api.fetchScheduledTasks.mockResolvedValue([TASK])
  api.fetchTaskRuns.mockResolvedValue([TASK.lastRun])
  render(<Tasks />)
})
afterEach(() => {
  cleanup()
  for (const id of ["task-1", "task-2", "new"]) dropEdits(id)
})

it("shows a task with its last failure, pauses it and deletes it only once confirmed", async () => {
  expect(await screen.findByRole("img", { name: "Last run failed" })).toBeTruthy()
  expect(screen.getByLabelText("Open Report").textContent).toContain("no worktree free")
  fireEvent.click(screen.getByLabelText("Pause Report"))
  await waitFor(() => expect(api.enableScheduledTask).toHaveBeenCalledWith("task-1", false))
  fireEvent.click(screen.getByLabelText("Delete Report"))
  expect(api.deleteScheduledTask).not.toHaveBeenCalled()
  fireEvent.click(screen.getByText("Yes"))
  await waitFor(() => expect(api.deleteScheduledTask).toHaveBeenCalledWith("task-1"))
})

it("makes a change once however often it is pressed, without holding up another task", async () => {
  cleanup()
  api.fetchScheduledTasks.mockResolvedValue([TASK, { ...TASK, id: "task-2", title: "Other" }])
  api.enableScheduledTask.mockReturnValue(new Promise(() => {}))
  render(<Tasks />)
  fireEvent.click(await screen.findByLabelText("Pause Report"))
  fireEvent.click(screen.getByLabelText("Pause Report"))
  fireEvent.click(screen.getByLabelText("Pause Other"))
  expect(api.enableScheduledTask.mock.calls).toEqual([["task-1", false], ["task-2", false]])
})

it("shows why a run was refused", async () => {
  api.runScheduledTask.mockRejectedValue(new Error("The last run has not ended yet"))
  fireEvent.click(await screen.findByLabelText("Run Report now"))
  expect((await screen.findByRole("alert")).textContent).toBe("The last run has not ended yet")
})

it("shows why the runs of a task could not be read", async () => {
  api.fetchTaskRuns.mockRejectedValue(new Error("The runs are unreadable"))
  fireEvent.click(await screen.findByLabelText("Open Report"))
  expect((await screen.findByRole("alert")).textContent).toBe("The runs are unreadable")
})

it("opens the session of the last run", async () => {
  api.fetchThread.mockResolvedValue({ threadId: "thread-1", title: "Report", cwd: "/git/app" })
  fireEvent.click(await screen.findByLabelText("Open Report"))
  fireEvent.click(await screen.findByLabelText(/^Open run of .*, failed$/))
  await waitFor(() => expect(onOpenItem).toHaveBeenCalledOnce())
})

async function writePrompt(text: string) {
  // The blank prompt takes a click and typing, kept when the field is left
  const field = await waitFor(() => { // The editing layer loads on first use
    fireEvent.click(screen.getByRole("group", { name: "Prompt" }).querySelector("[data-markdown-root]")!)
    return screen.getByLabelText("Block")
  })
  const editor = EditorView.findFromDOM(field)!
  act(() => editor.dispatch({ changes: { from: 0, insert: text } }))
  fireEvent.blur(editor.contentDOM)
}

it("creates a task from the page, which then shows it", async () => {
  api.createScheduledTask.mockResolvedValue(TASK)
  fireEvent.click(screen.getByLabelText("New scheduled task"))
  fireEvent.change(screen.getByLabelText("Title"), { target: { value: "Weekly" } })
  await writePrompt("Go.")
  expect(screen.getByText("Create")).toHaveProperty("disabled", true)
  fireEvent.click(screen.getByLabelText("Folder"))
  fireEvent.click(screen.getByRole("option", { name: "app" }))
  fireEvent.click(screen.getByText("Create"))
  await waitFor(() => expect(api.createScheduledTask).toHaveBeenCalledOnce())
  expect(api.createScheduledTask.mock.calls[0][0]).toMatchObject({ title: "Weekly", prompt: "Go.", cwd: "/git/app", schedule: { cron: "0 8 * * *" } })
  expect(await screen.findByDisplayValue("Report")).toBeTruthy()
  expect(screen.queryByText("Create")).toBeNull()
})

it("offers to save only what changed, and stays open", async () => {
  api.replaceScheduledTask.mockResolvedValue({ ...TASK, title: "Renamed" })
  fireEvent.click(await screen.findByLabelText("Open Report"))
  const title = await screen.findByLabelText("Title")
  expect(screen.queryByText("Save")).toBeNull()
  fireEvent.change(title, { target: { value: "Renamed" } })
  fireEvent.click(screen.getByText("Save"))
  await waitFor(() => expect(screen.queryByText("Save")).toBeNull())
  expect(screen.getByDisplayValue("Renamed")).toBeTruthy()
})

it("keeps the form open with what was typed when saving is refused", async () => {
  api.replaceScheduledTask.mockRejectedValue(new Error("No such folder: /git/app"))
  fireEvent.click(await screen.findByLabelText("Open Report"))
  fireEvent.change(await screen.findByLabelText("Title"), { target: { value: "Renamed" } })
  fireEvent.click(screen.getByText("Save"))
  expect((await screen.findByRole("alert")).textContent).toContain("No such folder")
  expect((screen.getByLabelText("Title") as HTMLInputElement).value).toBe("Renamed")
})

it("drops a failed read's error once the list is read again", async () => {
  cleanup()
  vi.useFakeTimers()
  try {
    api.fetchScheduledTasks.mockRejectedValueOnce(new Error("Backend unreachable"))
    await act(async () => { render(<Tasks />) })
    expect(screen.getByRole("alert").textContent).toBe("Backend unreachable")
    await act(() => vi.advanceTimersByTimeAsync(4_000))
    expect(screen.queryByRole("alert")).toBeNull()
    expect(screen.getByLabelText("Open Report")).toBeTruthy()
  } finally {
    vi.useRealTimers()
  }
})

it("resumes a single run paused before its time, and cannot resume one that is over", async () => {
  cleanup()
  const single = { ...TASK, enabled: false, nextRunAt: null, lastRun: null }
  api.fetchScheduledTasks.mockResolvedValue([
    { ...single, id: "ahead", title: "Ahead", schedule: { runAt: "2999-01-01T07:00:00Z", biweekly: false, timezone: "Europe/Berlin" } },
    { ...single, id: "past", title: "Past", schedule: { runAt: "2001-01-01T07:00:00Z", biweekly: false, timezone: "Europe/Berlin" } },
  ])
  render(<Tasks />)
  fireEvent.click(await screen.findByLabelText("Resume Ahead"))
  await waitFor(() => expect(api.enableScheduledTask).toHaveBeenCalledWith("ahead", true))
  expect(screen.getByText("Paused")).toBeTruthy()
  expect(screen.getByText("Expired")).toBeTruthy()
  expect(screen.queryByLabelText("Resume Past")).toBeNull()
})

it("shows the task its view names, as after a reload", async () => {
  cleanup()
  render(<ScheduledTaskPage isShown taskId="task-1" onCreated={vi.fn()} />)
  expect(await screen.findByDisplayValue("Report")).toBeTruthy()
})

it("registers a model picked in a preview and shows what runs", async () => {
  const offer = (id: string) => ({ id, label: id, thinkingLevels: ["off"], defaultThinking: "off" })
  catalog.harnesses = [{ id: "pi-bare", label: "Pi", available: true, models: [offer("anthropic/claude-opus-5"), offer("mistral/deepseek")] }]
  preview.isPreview = true
  api.fetchScheduledTasks.mockResolvedValue([{ ...TASK, model: { harness: "pi-bare", model: "anthropic/claude-opus-5", thinking: null } }])
  cleanup()
  render(<Tasks />)
  fireEvent.click(await screen.findByLabelText("Open Report"))
  await waitFor(() => expect(screen.getByLabelText("Model").textContent).toContain("mistral/deepseek"))
  fireEvent.click(screen.getByLabelText("Model"))
  fireEvent.click(screen.getByRole("option", { name: "anthropic/claude-opus-5" }))
  expect(preview.picked).toEqual(["anthropic/claude-opus-5"])
  expect(screen.getByLabelText("Model").textContent).toContain("anthropic/claude-opus-5")
})

it("reads a task and its runs only while its page can be seen", async () => {
  const page = (isShown: boolean) => <ScheduledTaskPage isShown={isShown} taskId="task-1" onCreated={vi.fn()} />
  const { rerender } = render(page(true))
  await waitFor(() => expect(api.fetchTaskRuns).toHaveBeenCalled())
  vi.useFakeTimers()
  try {
    rerender(page(false))
    const reads = () => [api.fetchScheduledTasks.mock.calls.length, api.fetchTaskRuns.mock.calls.length]
    const before = reads()
    await act(() => vi.advanceTimersByTimeAsync(60_000))
    expect(reads()).toEqual(before)
    rerender(page(true))
    expect(reads()).toEqual(before.map((count) => count + 1))
  } finally {
    vi.useRealTimers()
  }
})

const titleField = async () => await screen.findByLabelText("Title") as HTMLInputElement

it("keeps unsaved edits while another task is open", async () => {
  const other = { ...TASK, id: "task-2", title: "Other" }
  api.fetchScheduledTasks.mockResolvedValue([TASK, other])
  cleanup()
  render(<Tasks />)
  fireEvent.click(await screen.findByLabelText("Open Report"))
  fireEvent.change(await titleField(), { target: { value: "Half typed" } })
  fireEvent.click(screen.getByLabelText("Open Other"))
  expect(await screen.findByDisplayValue("Other")).toBeTruthy()
  fireEvent.click(screen.getByLabelText("Open Report"))
  expect(await screen.findByDisplayValue("Half typed")).toBeTruthy()
  fireEvent.change(await titleField(), { target: { value: "Report" } })
  expect(screen.queryByText("Save")).toBeNull()
})

it("takes over a change made elsewhere, over unsaved edits only when asked to", async () => {
  cleanup()
  vi.useFakeTimers()
  try {
    const read = async (title: string) => {
      api.fetchScheduledTasks.mockResolvedValue([{ ...TASK, title }])
      await act(() => vi.advanceTimersByTimeAsync(4_000))
    }
    await act(async () => { render(<ScheduledTaskPage isShown taskId="task-1" onCreated={vi.fn()} />) })
    await read("By an agent")
    const title = screen.getByLabelText("Title") as HTMLInputElement
    expect(title.value).toBe("By an agent")
    fireEvent.change(title, { target: { value: "Mine" } })
    expect(screen.queryByRole("status")).toBeNull()
    await read("By an agent again")
    expect(title.value).toBe("Mine")
    expect(screen.getByRole("status").textContent).toContain("changed elsewhere")
    fireEvent.click(screen.getByText("Discard my edits"))
    expect(title.value).toBe("By an agent again")
    expect(screen.queryByRole("status")).toBeNull()

    fireEvent.change(title, { target: { value: "Saved" } })
    api.replaceScheduledTask.mockResolvedValue({ ...TASK, title: "Saved" })
    api.fetchScheduledTasks.mockReturnValue(new Promise(() => {}))
    await act(async () => { fireEvent.click(screen.getByText("Save")) })
    expect(title.value).toBe("Saved")
  } finally {
    vi.useRealTimers()
  }
})

it("does not replace the page opened while a new task was being stored", async () => {
  cleanup()
  const onCreated = vi.fn()
  let store = (_task: ScheduledTask) => {}
  api.createScheduledTask.mockReturnValue(new Promise<ScheduledTask>((resolve) => { store = resolve }))
  const { unmount } = render(<ScheduledTaskPage isShown taskId="new" onCreated={onCreated} />)
  fireEvent.change(await titleField(), { target: { value: "Weekly" } })
  await writePrompt("Go.")
  fireEvent.click(screen.getByLabelText("Folder"))
  fireEvent.click(screen.getByRole("option", { name: "app" }))
  fireEvent.click(screen.getByText("Create"))
  await waitFor(() => expect(api.createScheduledTask).toHaveBeenCalledOnce())
  unmount()
  await act(async () => store(TASK))
  expect(onCreated).not.toHaveBeenCalled()
})

it("knows its own save when the page was left and opened again before it ended", async () => {
  cleanup()
  let store = (_task: ScheduledTask) => {}
  api.replaceScheduledTask.mockReturnValue(new Promise<ScheduledTask>((resolve) => { store = resolve }))
  const page = <ScheduledTaskPage isShown taskId="task-1" onCreated={vi.fn()} />
  const { unmount } = render(page)
  fireEvent.change(await titleField(), { target: { value: "Renamed" } })
  fireEvent.click(screen.getByText("Save"))
  await waitFor(() => expect(api.replaceScheduledTask).toHaveBeenCalledOnce())
  unmount()
  api.fetchScheduledTasks.mockResolvedValue([{ ...TASK, title: "Renamed" }])
  render(page)
  expect(await screen.findByDisplayValue("Renamed")).toBeTruthy()
  expect(screen.queryByRole("status")).toBeNull()
  await act(async () => store({ ...TASK, title: "Renamed" }))
  expect(screen.queryByText("Save")).toBeNull()
  expect(screen.queryByRole("status")).toBeNull()
  expect(screen.getByDisplayValue("Renamed")).toBeTruthy()
})

it("takes over a return to the content from before its own save", async () => {
  cleanup()
  vi.useFakeTimers()
  try {
    const read = async (title: string) => {
      api.fetchScheduledTasks.mockResolvedValue([{ ...TASK, title }])
      await act(() => vi.advanceTimersByTimeAsync(4_000))
    }
    await act(async () => { render(<ScheduledTaskPage isShown taskId="task-1" onCreated={vi.fn()} />) })
    const title = screen.getByLabelText("Title") as HTMLInputElement
    const save = async () => {
      fireEvent.change(title, { target: { value: "Saved" } })
      api.replaceScheduledTask.mockResolvedValue({ ...TASK, title: "Saved" })
      await act(async () => { fireEvent.click(screen.getByText("Save")) })
      await read("Saved")
    }
    await save()
    await read(TASK.title)
    expect(title.value).toBe(TASK.title)

    await save()
    fireEvent.change(title, { target: { value: "Mine" } })
    await read(TASK.title)
    expect(title.value).toBe("Mine")
    expect(screen.getByRole("status").textContent).toContain("changed elsewhere")
  } finally {
    vi.useRealTimers()
  }
})
