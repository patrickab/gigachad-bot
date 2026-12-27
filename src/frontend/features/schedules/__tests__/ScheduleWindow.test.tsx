import { EditorView } from "@codemirror/view"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import "@/components/content/markdown/MarkdownRenderer"
import type { ScheduledTask } from "@/lib/domain/schedules"
import { ScheduleWindow } from "../ScheduleWindow"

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
const onClose = vi.fn()
const onOpenItem = vi.fn()

beforeEach(() => {
  vi.resetAllMocks()
  sessionStorage.clear()
  catalog.harnesses = []
  preview.picked = []
  preview.isPreview = false
  api.fetchScheduledTasks.mockResolvedValue([TASK])
  api.fetchTaskRuns.mockResolvedValue([TASK.lastRun])
  render(<ScheduleWindow onClose={onClose} onOpenItem={onOpenItem} />)
})
afterEach(cleanup)

it("shows a task with its last failure, pauses it and deletes it only once confirmed", async () => {
  expect(await screen.findByText("no worktree free")).toBeTruthy()
  fireEvent.click(screen.getByRole("switch", { name: "Report enabled" }))
  await waitFor(() => expect(api.enableScheduledTask).toHaveBeenCalledWith("task-1", false))
  fireEvent.click(screen.getByLabelText("Delete Report"))
  expect(api.deleteScheduledTask).not.toHaveBeenCalled()
  fireEvent.click(screen.getByText("Yes"))
  await waitFor(() => expect(api.deleteScheduledTask).toHaveBeenCalledWith("task-1"))
})

it("shows why a run was refused", async () => {
  api.runScheduledTask.mockRejectedValue(new Error("The last run has not ended yet"))
  fireEvent.click(await screen.findByLabelText("Run Report now"))
  expect((await screen.findByRole("alert")).textContent).toBe("The last run has not ended yet")
})

it("opens the session of the last run and closes", async () => {
  api.fetchThread.mockResolvedValue({ threadId: "thread-1", title: "Report", cwd: "/git/app" })
  fireEvent.click(await screen.findByLabelText("Open last run of Report, failed"))
  await waitFor(() => expect(onClose).toHaveBeenCalled())
  expect(onOpenItem).toHaveBeenCalledOnce()
})

it("creates a task from the form and returns to the list", async () => {
  api.createScheduledTask.mockResolvedValue(TASK)
  fireEvent.click(screen.getByLabelText("New scheduled task"))
  fireEvent.change(screen.getByLabelText("Title"), { target: { value: "Weekly" } })
  // The blank prompt takes a click and typing, kept when the field is left
  const field = await waitFor(() => { // The editing layer loads on first use
    fireEvent.click(screen.getByRole("group", { name: "Prompt" }).querySelector("[data-markdown-root]")!)
    return screen.getByLabelText("Block")
  })
  const editor = EditorView.findFromDOM(field)!
  act(() => editor.dispatch({ changes: { from: 0, insert: "Go." } }))
  fireEvent.blur(editor.contentDOM)
  expect(screen.getByText("Create")).toHaveProperty("disabled", true)
  fireEvent.click(screen.getByLabelText("Folder"))
  fireEvent.click(screen.getByRole("option", { name: "app" }))
  fireEvent.click(screen.getByText("Create"))
  await waitFor(() => expect(api.createScheduledTask).toHaveBeenCalledOnce())
  expect(api.createScheduledTask.mock.calls[0][0]).toMatchObject({ title: "Weekly", prompt: "Go.", cwd: "/git/app", schedule: { cron: "0 8 * * *" } })
  expect(await screen.findByLabelText("Open Report")).toBeTruthy()
})

it("keeps the form open with what was typed when saving is refused", async () => {
  api.replaceScheduledTask.mockRejectedValue(new Error("No such folder: /git/app"))
  fireEvent.click(await screen.findByLabelText("Open Report"))
  fireEvent.change(screen.getByLabelText("Title"), { target: { value: "Renamed" } })
  fireEvent.click(screen.getByText("Save"))
  expect((await screen.findByRole("alert")).textContent).toContain("No such folder")
  expect((screen.getByLabelText("Title") as HTMLInputElement).value).toBe("Renamed")
})

it("drops a failed read's error once the list is read again", async () => {
  cleanup()
  vi.useFakeTimers()
  try {
    api.fetchScheduledTasks.mockRejectedValueOnce(new Error("Backend unreachable"))
    await act(async () => { render(<ScheduleWindow onClose={onClose} onOpenItem={onOpenItem} />) })
    expect(screen.getByRole("alert").textContent).toBe("Backend unreachable")
    await act(() => vi.advanceTimersByTimeAsync(4_000))
    expect(screen.queryByRole("alert")).toBeNull()
    expect(screen.getByLabelText("Open Report")).toBeTruthy()
  } finally {
    vi.useRealTimers()
  }
})

it("resumes a single run paused before its time, and offers no switch once it is over", async () => {
  cleanup()
  const single = { ...TASK, enabled: false, nextRunAt: null, lastRun: null }
  api.fetchScheduledTasks.mockResolvedValue([
    { ...single, id: "ahead", title: "Ahead", schedule: { runAt: "2999-01-01T07:00:00Z", biweekly: false, timezone: "Europe/Berlin" } },
    { ...single, id: "past", title: "Past", schedule: { runAt: "2001-01-01T07:00:00Z", biweekly: false, timezone: "Europe/Berlin" } },
  ])
  render(<ScheduleWindow onClose={onClose} onOpenItem={onOpenItem} />)
  fireEvent.click(await screen.findByRole("switch", { name: "Ahead enabled" }))
  await waitFor(() => expect(api.enableScheduledTask).toHaveBeenCalledWith("ahead", true))
  expect(screen.getByText("Paused")).toBeTruthy()
  expect(screen.getByText("Expired")).toBeTruthy()
  expect(screen.queryByRole("switch", { name: "Past enabled" })).toBeNull()
})

it("opens at the task that was open before a reload", async () => {
  fireEvent.click(await screen.findByLabelText("Open Report"))
  cleanup()
  render(<ScheduleWindow onClose={onClose} onOpenItem={onOpenItem} />)
  expect(await screen.findByDisplayValue("Report")).toBeTruthy()
})

it("registers a model picked in a preview and shows what runs", async () => {
  const offer = (id: string) => ({ id, label: id, thinkingLevels: ["off"], defaultThinking: "off" })
  catalog.harnesses = [{ id: "pi-bare", label: "Pi", available: true, models: [offer("anthropic/claude-opus-5"), offer("mistral/deepseek")] }]
  preview.isPreview = true
  api.fetchScheduledTasks.mockResolvedValue([{ ...TASK, model: { harness: "pi-bare", model: "anthropic/claude-opus-5", thinking: null } }])
  cleanup()
  render(<ScheduleWindow onClose={onClose} onOpenItem={onOpenItem} />)
  fireEvent.click(await screen.findByLabelText("Open Report"))
  await waitFor(() => expect(screen.getByLabelText("Model").textContent).toContain("mistral/deepseek"))
  fireEvent.click(screen.getByLabelText("Model"))
  fireEvent.click(screen.getByRole("option", { name: "anthropic/claude-opus-5" }))
  expect(preview.picked).toEqual(["anthropic/claude-opus-5"])
  expect(screen.getByLabelText("Model").textContent).toContain("anthropic/claude-opus-5")
})
