// The dialog that starts a factory task: what it sends, the models it offers and when it refuses to start.
import { describe, it, expect, vi, beforeEach } from "vitest"
import { act, fireEvent, render, renderHook, waitFor } from "@testing-library/react"
import type { FactoryResolvedSettings, FactoryTaskStart } from "@/lib/domain/factory"

const core = vi.hoisted(() => ({
  startTask: vi.fn<(body: FactoryTaskStart) => Promise<unknown>>(),
  listTasks: vi.fn<(repo: string) => Promise<unknown[]>>(),
  getSettings: vi.fn<(repo: string) => Promise<FactoryResolvedSettings>>(),
  getModels: vi.fn<() => Promise<string[]>>(),
}))
const api = vi.hoisted(() => ({
  uploadFactoryImage: vi.fn(async (image: File) => `/stored/${image.name}`),
  callFactory: vi.fn(async (action: string, params: Record<string, unknown>) => {
    const repo = params.repo as string
    if (action === "models.get") return { models: await core.getModels() }
    if (action === "tasks.start") return core.startTask(params as unknown as FactoryTaskStart)
    if (action === "tasks.list") return { tasks: await core.listTasks(repo) }
    if (action === "settings.get") {
      const resolved = await core.getSettings(repo)
      return { stored: {}, resolved, defaults: resolved }
    }
    throw new Error(`unexpected ${action}`)
  }),
}))

const MODELS = ["anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5"]

vi.mock("@/lib/client/api", () => api)

import { NewTaskDialog } from "@/features/factory/NewTaskDialog"
import { retryLaunch, useFactoryLaunches } from "@/features/factory/useFactoryTasks"
import { textDrafts } from "@/lib/draftStore"
import { RESOLVED_SETTINGS } from "./factoryTask"

const REPO = "/home/me/git/gigachad-bot"

beforeEach(() => {
  localStorage.clear()
  core.startTask.mockReset().mockResolvedValue({})
  core.getSettings.mockReset().mockResolvedValue(RESOLVED_SETTINGS)
  core.listTasks.mockReset().mockResolvedValue([])
  core.getModels.mockReset().mockResolvedValue(MODELS)
})

function fill(view: ReturnType<typeof render>) {
  fireEvent.change(view.getByLabelText("Title"), { target: { value: " fix: keep the header in view " } })
  fireEvent.change(view.getByLabelText("Request"), { target: { value: " Make it sticky " } })
}

describe("NewTaskDialog", () => {
  it("starts a task in the repo by path with the repo's settings", async () => {
    const onClose = vi.fn()
    const view = render(<NewTaskDialog repo={REPO} open onClose={onClose} />)
    await waitFor(() => expect(view.getByLabelText("Model of big")).toBeEnabled())
    expect(core.getSettings).toHaveBeenCalledWith(REPO)

    fill(view)
    fireEvent.click(view.getByRole("button", { name: "Start" }))

    expect(onClose).toHaveBeenCalled()
    expect(core.startTask).toHaveBeenCalledWith({ repo: REPO, title: "fix: keep the header in view", request: "Make it sticky" })
  })

  it("stores attached images and appends their paths to the request", async () => {
    const onClose = vi.fn()
    const view = render(<NewTaskDialog repo={REPO} open onClose={onClose} />)
    await waitFor(() => expect(view.getByLabelText("Model of big")).toBeEnabled())
    fill(view)
    fireEvent.change(view.getByLabelText("Image files"), { target: { files: [new File(["x"], "shot.png", { type: "image/png" }), new File(["y"], "notes.txt", { type: "text/plain" })] } })
    expect(view.getByText("shot.png")).toBeTruthy()
    expect(view.queryByText("notes.txt")).toBeNull()

    fireEvent.click(view.getByRole("button", { name: "Start" }))

    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(api.uploadFactoryImage).toHaveBeenCalledTimes(1)
    expect(core.startTask).toHaveBeenCalledWith({ repo: REPO, title: "fix: keep the header in view", request: "Make it sticky\n\nImages (open them with the read tool):\n- /stored/shot.png" })
  })

  it.each([
    ["sends the big model picked when it differs from the repo's", ["anthropic/claude-opus-5-5"], { big: "anthropic/claude-opus-5-5" }],
    ["sends no models when the big model picked is the repo's", ["anthropic/claude-sonnet-5-5"], undefined],
    ["sends no models when the pick is reset to the repo default", ["anthropic/claude-opus-5-5", "Repo default (anthropic/claude-sonnet-5-5)"], undefined],
  ])("offers only the big model and %s", async (_case, picks, sentModels) => {
    core.getSettings.mockResolvedValue({ ...RESOLVED_SETTINGS, models: { ...RESOLVED_SETTINGS.models, big: "anthropic/claude-sonnet-5-5" } })
    const view = render(<NewTaskDialog repo={REPO} open onClose={vi.fn()} />)
    await waitFor(() => expect(view.getByLabelText("Model of big")).toBeEnabled())
    expect(view.queryByLabelText("Model of reviewer")).toBeNull()

    fill(view)
    for (const pick of picks) {
      fireEvent.click(view.getByLabelText("Model of big"))
      fireEvent.click(await view.findByRole("option", { name: pick }))
    }
    fireEvent.click(view.getByRole("button", { name: "Start" }))

    await waitFor(() => expect(core.startTask).toHaveBeenCalled())
    expect(core.startTask.mock.calls[0][0].overrides?.models).toEqual(sentModels)
  })

  it("offers exactly the factory models list", async () => {
    const view = render(<NewTaskDialog repo={REPO} open onClose={vi.fn()} />)
    await waitFor(() => expect(view.getByLabelText("Model of big")).toBeEnabled())
    fireEvent.click(view.getByLabelText("Model of big"))
    await waitFor(() => expect(view.getAllByRole("option").map((option) => option.textContent)).toEqual([
      "Repo default (anthropic/claude-opus-5-5)", "anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5",
    ]))
  })

  it("does not start a task while the factory models list is empty and points at the settings", async () => {
    core.getModels.mockResolvedValue([])
    const view = render(<NewTaskDialog repo={REPO} open onClose={vi.fn()} />)
    expect(await view.findByRole("alert")).toHaveTextContent("No factory models are set (add them in the factory settings)")
    await waitFor(() => expect(view.getByLabelText("Model of big")).toBeEnabled())

    fill(view)
    expect(view.getByRole("button", { name: "Start" })).toBeDisabled()
    expect(core.startTask).not.toHaveBeenCalled()
  })

  it("does not start a task before the title, the request and the repo's settings are there", async () => {
    const settings = Promise.withResolvers<FactoryResolvedSettings>()
    core.getSettings.mockReturnValue(settings.promise)
    const view = render(<NewTaskDialog repo={REPO} open onClose={vi.fn()} />)
    const start = view.getByRole("button", { name: "Start" })

    fill(view)
    expect(start).toBeDisabled()
    expect(view.getByLabelText("Model of big")).toBeDisabled()
    settings.resolve(RESOLVED_SETTINGS)
    await waitFor(() => expect(start).toBeEnabled())

    fireEvent.change(view.getByLabelText("Request"), { target: { value: "  " } })
    expect(start).toBeDisabled()
  })

  it.each([
    ["is longer than a commit title", `feat(factory): ${"x".repeat(65)}`, /80 characters, at most 72/],
    ["holds an ID of the factory", "fix: what plan-12 left open", /"plan-12", an ID of the factory/],
  ])("does not start a task whose title %s, and says why", async (_case, refused, reason) => {
    const view = render(<NewTaskDialog repo={REPO} open onClose={vi.fn()} />)
    await waitFor(() => expect(view.getByLabelText("Model of big")).toBeEnabled())
    fill(view)

    fireEvent.change(view.getByLabelText("Title"), { target: { value: refused } })

    expect(view.getByRole("button", { name: "Start" })).toBeDisabled()
    expect(view.getByLabelText("Title")).toHaveAccessibleDescription(reason)
  })

  it("starts only a task whose title is a conventional commit subject", async () => {
    const view = render(<NewTaskDialog repo={REPO} open onClose={vi.fn()} />)
    await waitFor(() => expect(view.getByLabelText("Model of big")).toBeEnabled())
    const title = view.getByLabelText("Title")
    const start = view.getByRole("button", { name: "Start" })
    fill(view)

    fireEvent.change(title, { target: { value: "Add dark mode" } })
    expect(start).toBeDisabled()
    expect(title).toHaveAccessibleDescription(/feat: /)
    fireEvent.submit(title)
    expect(core.startTask).not.toHaveBeenCalled()

    fireEvent.change(title, { target: { value: "feat: add dark mode" } })
    expect(title).not.toHaveAccessibleDescription()
    fireEvent.click(start)
    expect(core.startTask).toHaveBeenCalledWith({ repo: REPO, title: "feat: add dark mode", request: "Make it sticky" })
  })

  const typedDrafts = () => ["title", "request"].map((field) => textDrafts.read(`new-task-${field}:${REPO}`))
  const TYPED = [" fix: keep the header in view ", " Make it sticky "]

  async function startWithAnswerPending() {
    const answer = Promise.withResolvers<unknown>()
    core.startTask.mockReturnValue(answer.promise)
    const view = render(<NewTaskDialog repo={REPO} open onClose={vi.fn()} />)
    await waitFor(() => expect(view.getByLabelText("Model of big")).toBeEnabled())
    fill(view)
    fireEvent.click(view.getByRole("button", { name: "Start" }))
    return { view, answer }
  }

  it("keeps the draft of a refused start and drops it once a retry is accepted", async () => {
    const { answer } = await startWithAnswerPending()
    expect(typedDrafts()).toEqual(TYPED)

    answer.reject(new Error("The factory is down"))
    const launches = renderHook(() => useFactoryLaunches(REPO))
    await waitFor(() => expect(launches.result.current.at(-1)?.error).toBe("The factory is down"))
    expect(typedDrafts()).toEqual(TYPED)

    core.startTask.mockResolvedValue({})
    await act(() => retryLaunch(REPO, launches.result.current.at(-1)!.id))
    expect(typedDrafts()).toEqual(["", ""])
  })

  it("drops the draft once the start is accepted", async () => {
    const { answer } = await startWithAnswerPending()

    answer.resolve({})

    await waitFor(() => expect(typedDrafts()).toEqual(["", ""]))
  })

  it("keeps a draft typed while the start was on its way", async () => {
    const { view, answer } = await startWithAnswerPending()
    fireEvent.change(view.getByLabelText("Request"), { target: { value: "The next task" } })

    answer.resolve({})

    await waitFor(() => expect(typedDrafts()).toEqual(["", "The next task"]))
  })
})
