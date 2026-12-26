// Tests of the new-task dialog with the factory calls stubbed: when Start is offered, and exactly what it sends.
import { describe, it, expect, vi, beforeEach } from "vitest"
import { fireEvent, render, waitFor } from "@testing-library/react"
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

/** The factory models list as the core holds it. */
const MODELS = ["anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5"]

vi.mock("@/lib/client/api", () => api)

import { NewTaskDialog } from "@/features/factory/NewTaskDialog"

const REPO = "/home/me/git/gigachad-bot"

const SETTINGS: FactoryResolvedSettings = { maxRounds: 3, preview: false, fixMinors: false, outputReportTokens: 0, outputStopTokens: 0, models: { cheap: "mistral/deepseek-v4-1-flash-1017", mini: "anthropic/claude-haiku-5-5", small: "anthropic/claude-sonnet-5-5", big: "anthropic/claude-opus-5-5", huge: "anthropic/claude-fable-5-2" }, roles: { coder: ["small", "big"], reviewer: "big", orchestrator: "huge", scout: "small", architect: "small", explainer: "big" } }

beforeEach(() => {
  core.startTask.mockReset().mockResolvedValue({})
  core.getSettings.mockReset().mockResolvedValue(SETTINGS)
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
    ["sends the big model picked when it differs from the repo's", "anthropic/claude-opus-5-5", { big: "anthropic/claude-opus-5-5" }],
    ["sends no models when the big model picked is the repo's", "anthropic/claude-sonnet-5-5", undefined],
  ])("offers only the big model and %s", async (_case, pickedModel, sentModels) => {
    core.getSettings.mockResolvedValue({ ...SETTINGS, models: { ...SETTINGS.models, big: "anthropic/claude-sonnet-5-5" } })
    const view = render(<NewTaskDialog repo={REPO} open onClose={vi.fn()} />)
    await waitFor(() => expect(view.getByLabelText("Model of big")).toBeEnabled())
    expect(view.queryByLabelText("Model of reviewer")).toBeNull()

    fill(view)
    fireEvent.click(view.getByLabelText("Model of big"))
    expect(view.getByRole("option", { name: "Repo default (anthropic/claude-sonnet-5-5)" })).toBeTruthy()
    fireEvent.click(await view.findByRole("option", { name: pickedModel }))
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
    let deliver: (settings: FactoryResolvedSettings) => void = () => {}
    core.getSettings.mockReturnValue(new Promise((resolve) => { deliver = resolve }))
    const view = render(<NewTaskDialog repo={REPO} open onClose={vi.fn()} />)
    const start = view.getByRole("button", { name: "Start" })

    fill(view)
    expect(start).toBeDisabled()
    expect(view.getByLabelText("Model of big")).toBeDisabled()
    deliver(SETTINGS)
    await waitFor(() => expect(start).toBeEnabled())

    fireEvent.change(view.getByLabelText("Request"), { target: { value: "  " } })
    expect(start).toBeDisabled()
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

  it("closes at once, before the backend answered the start", async () => {
    core.startTask.mockReturnValue(new Promise(() => {}))
    const onClose = vi.fn()
    const view = render(<NewTaskDialog repo={REPO} open onClose={onClose} />)
    await waitFor(() => expect(view.getByLabelText("Model of big")).toBeEnabled())

    fill(view)
    fireEvent.click(view.getByRole("button", { name: "Start" }))

    expect(onClose).toHaveBeenCalledTimes(1)
    expect(core.startTask).toHaveBeenCalledTimes(1)
  })
})
