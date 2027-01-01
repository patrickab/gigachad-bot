// Tests of the tree's groups: what they remember, whose plans they list, and what they offer for a plan or a fast-lane task.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ApiError } from "@/lib/client"

const api = vi.hoisted(() => ({ callFactory: vi.fn(), listDecided: vi.fn(async () => []), loadFileViewerText: vi.fn(), writeRootFile: vi.fn() }))

vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { taskRow } from "@/lib/domain/__tests__/taskRowSample"
import { AgentWindowContext } from "../agentWindow"
import { FactorySidebar } from "../FactorySidebar"
import { switchPlanScope } from "../usePlanPages"
import { brainstormOf, graphNode, idea, plan, question, REF } from "./brainstormBuilders"

/** Nothing has a landing time, so what landed stands under "Landed earlier". */
const BRAINSTORM = brainstormOf(
  {
    idea: [
      idea("iN", { title: "Asking idea" }), idea("iI", { title: "Open idea" }), idea("iL", { title: "Landed idea" }),
      idea("iP", { title: "Parked idea", parked: "yes" }),
    ],
    question: [question("qN", ["iN"], { title: "Which way?", text: "" })],
    plan: [
      plan("pB", { plan_name: "building-plan", factory_plans: ["repo/building-plan"] }),
      plan("pL", { plan_name: "landed-plan", factory_plans: ["repo/landed-plan"] }),
    ],
  },
  [graphNode("wave", "wB", ["pB"], { status: "building", state: "running" })],
  { iL: "landed", iP: "parked", pB: "building", pL: "landed" },
)

beforeEach(() => {
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "brainstorm.get") return BRAINSTORM
    throw new ApiError("unknown", 404, "not_found")
  })
})

afterEach(() => switchPlanScope("session", "local"))

const sidebar = (origin: string | null, ownIds: readonly string[] | null = null) => (
  <FactorySidebar brainstormRef={REF} viewOf="session" ownIds={ownIds && new Set(ownIds)} origin={origin} isShown onOpenItem={vi.fn()} onOpenAnalytics={vi.fn()} selectedId={null} />
)
const renderPanel = async (origin: string | null = null, ownIds: readonly string[] | null = null) => {
  render(sidebar(origin, ownIds))
  await screen.findByRole("button", { name: /^Being built/ })
}
const groupToggle = (title: string) => within(screen.getByRole("region", { name: title })).getAllByRole("button")[0]
const openStates = () => ["Being built", "Landed earlier"].map((title) => groupToggle(title).getAttribute("aria-expanded"))
const counts = () => screen.getAllByRole("region").map((region) => within(region).getAllByRole("button")[0].textContent)

describe("the tree's groups", () => {
  it("keep the owner's toggles across a remount", async () => {
    await renderPanel()
    fireEvent.click(groupToggle("Being built"))
    fireEvent.click(groupToggle("Landed earlier"))
    expect(screen.getByRole("group", { name: "landed-plan" })).toBeInTheDocument()
    cleanup()

    await renderPanel()
    expect(openStates()).toEqual(["false", "true"])
  })

  it("list only the session's own cards, questions and tasks until switched to Global", async () => {
    const owners: Record<string, string[] | undefined> = { iI: ["mine"], pB: ["my-thread"], pL: ["other"], iN: ["other"], iP: undefined }
    const owned = <Item extends { id: string }>(log: { seq: number; items: Item[] }) =>
      ({ ...log, items: log.items.map((item) => ({ ...item, sessions: owners[item.id] })) })
    const { idea: ideas, plan: plans } = BRAINSTORM.logs
    const fastLaneTask = (id: string, origin: string) => taskRow({ id, title: id, origin })
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.get") return { ...BRAINSTORM, logs: { ...BRAINSTORM.logs, idea: owned(ideas), plan: owned(plans) } }
      if (action === "tasks.list") return { tasks: [fastLaneTask("my-task", "mine"), fastLaneTask("other-task", "other")] }
      throw new ApiError("unknown", 404, "not_found")
    })
    await renderPanel("mine", ["mine", "my-thread"])
    await waitFor(() => expect(counts()).toEqual(["Being built2", "Ideas1"]))

    fireEvent.click(screen.getByRole("button", { name: "Global" }))
    expect(counts()).toEqual(["Waits for you1", "Being built3", "Landed earlier2", "Ideas2", "Parked1"])
  })
})

it("lists a fast-lane task by its state, which opens its agent, and keeps its question out of what waits for the owner", async () => {
  const openAgentWindow = vi.fn()
  const waiting = taskRow({ id: "w1", title: "Waits", state: "waiting_answer", question: "Which branch?" })
  const merged = taskRow({ id: "m1", title: "Merged", state: "done", merged: "abc", at: new Date().toISOString() })
  api.callFactory.mockImplementation(async (action: string) => action === "tasks.list" ? { tasks: [taskRow({ title: "Running" }), waiting, merged] } : BRAINSTORM)
  render(<AgentWindowContext.Provider value={openAgentWindow}>{sidebar(null)}</AgentWindowContext.Provider>)

  fireEvent.click(await screen.findByRole("button", { name: "Running" }))
  expect(openAgentWindow).toHaveBeenCalledWith(`coder:${taskRow().id}`)
  const groupOf = (title: string) => screen.getByRole("group", { name: title }).closest("section")?.getAttribute("aria-label")
  expect([groupOf("Running"), groupOf("Waits"), groupOf("Merged")]).toEqual(["Being built", "Being built", "Landed since you last looked"])
  expect(screen.queryByText(/Which branch\?/)).toBeNull()
})

it("offers to stop a plan being built and to delete a landed one, each after a question", async () => {
  render(sidebar("session-1"))
  const building = within(await screen.findByRole("group", { name: "building-plan" }))
  expect(building.queryByRole("button", { name: /^(Rename|Delete)$/ })).toBeNull()
  fireEvent.click(building.getByRole("button", { name: "Stop" }))
  expect(api.callFactory).not.toHaveBeenCalledWith("plans.stop", expect.anything(), expect.anything())
  fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Stop" }))
  await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("plans.stop", { repo: REF.repo, plan: "pB" }, { origin: "session-1" }))

  fireEvent.click(groupToggle("Landed earlier"))
  const landed = within(screen.getByRole("group", { name: "landed-plan" }))
  expect(landed.queryByRole("button", { name: "Stop" })).toBeNull()
  expect(landed.getByRole("button", { name: "Delete" })).toBeInTheDocument()
})

it("offers changes to a plan only to a session, and says how to get them otherwise", async () => {
  const buttons = () => screen.queryAllByRole("button", { name: /^(Rename|Delete|Park|Unpark|Stop)$/ })
  await renderPanel(null)
  await waitFor(() => expect(screen.getAllByText("building-plan").length).toBeGreaterThan(0))
  expect(buttons()).toEqual([])
  fireEvent.click(screen.getByRole("button", { name: /Which way/ }))
  expect(screen.getByText(/Send a first message/)).toBeInTheDocument()
  cleanup()
  render(sidebar("session-1"))
  await waitFor(() => expect(buttons().length).toBeGreaterThan(0))
  fireEvent.click(screen.getByRole("button", { name: /Which way/ }))
  expect(screen.queryByText(/Send a first message/)).toBeNull()
})
