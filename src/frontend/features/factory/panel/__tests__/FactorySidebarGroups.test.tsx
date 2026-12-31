// Tests of the overview's groups Planning, Building and Landed: their cards, counts, scope, and what they offer for a plan.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { ApiError } from "@/lib/client"
import { planTree } from "../planTree"

const api = vi.hoisted(() => ({ callFactory: vi.fn(), listDecided: vi.fn(async () => []), loadFileViewerText: vi.fn(), writeRootFile: vi.fn() }))

vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
vi.mock("../planTree", async (importActual) => {
  const actual = await importActual<typeof import("../planTree")>()
  return { ...actual, planTree: vi.fn(actual.planTree) }
})
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { taskRow } from "@/lib/domain/__tests__/taskRowSample"
import { AgentWindowContext } from "../agentWindow"
import { FactorySidebar } from "../FactorySidebar"
import { brainstormOf, idea, plan, question, REF } from "./brainstormBuilders"
import { BrainstormWithPage } from "./brainstormWithPage"

/** One card per section but Landed, which has two: planning 3 (Needs you, Ideas, Parked), building 1, landed 2. */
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
  [],
  { iL: "landed", iP: "parked", pB: "building", pL: "landed" },
)

beforeEach(() => {
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "brainstorm.get") return BRAINSTORM
    throw new ApiError("unknown", 404, "not_found")
  })
})

/** No page is open and no decision is to be revealed. */
const NOTHING_OPEN = { selectedId: null, revealDecisionId: null, onRevealed: () => {} }

const renderPanel = async (origin: string | null = null, otherOwnIds?: string[]) => {
  render(<FactorySidebar brainstormRef={REF} isFactorySession={origin !== null} origin={origin} otherOwnIds={otherOwnIds} isShown onOpenItem={vi.fn()} {...NOTHING_OPEN} />)
  await within(plansPanel()).findByRole("button", { name: /^Building/ })
}
const plansPanel = () => document.body
const groupToggle = (title: string) => within(within(plansPanel()).getByRole("region", { name: title })).getAllByRole("button")[0]
const openStates = () => ["Planning", "Building", "Landed"].map((title) => groupToggle(title).getAttribute("aria-expanded"))
const answerWithout = (cardIds: string[]) => ({
  ...BRAINSTORM,
  logs: { ...BRAINSTORM.logs, idea: { seq: 1, items: BRAINSTORM.logs.idea.items.filter((item) => !cardIds.includes(item.id)) } },
  graph: { ...BRAINSTORM.graph, nodes: BRAINSTORM.graph.nodes.filter((node) => !cardIds.includes(node.id) && !node.from.some((id) => cardIds.includes(id))) },
})

describe("Plans groups", () => {
  it("starts Planning closed when it has no cards", async () => {
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.get") return answerWithout(["iN", "iI", "iP"])
      throw new ApiError("unknown", 404, "not_found")
    })
    await renderPanel()

    expect(groupToggle("Planning")).toHaveTextContent("Planning0")
    expect(openStates()).toEqual(["false", "true", "false"])
  })

  it("keeps the owner's toggles across a remount", async () => {
    await renderPanel()
    fireEvent.click(groupToggle("Building"))
    fireEvent.click(groupToggle("Landed"))
    expect(within(plansPanel()).getByRole("group", { name: "landed-plan" })).toBeInTheDocument()
    cleanup()

    await renderPanel()
    expect(openStates()).toEqual(["true", "false", "true"])
  })

  it("builds a plan's tree only once its group is open", async () => {
    const builtPlanIds = () => vi.mocked(planTree).mock.calls.map(([source]) => source.plan.id)
    vi.mocked(planTree).mockClear()
    await renderPanel()
    expect(new Set(builtPlanIds())).toEqual(new Set(["pB"]))

    fireEvent.click(groupToggle("Landed"))
    expect(builtPlanIds()).toContain("pL")
  })

  it("lists only the session's own cards and questions until switched to Global, and remembers the switch", async () => {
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
    const counts = () => ["Planning", "Building", "Landed"].map((title) => groupToggle(title).textContent)
    const scope = (name: string) => screen.getByRole("button", { name })
    await renderPanel("mine", ["my-thread"])
    await waitFor(() => expect(counts()).toEqual(["Planning1", "Building2", "Landed0"]))
    expect(within(plansPanel()).queryByRole("region", { name: "Decide" })).toBeNull()

    fireEvent.click(scope("Global"))
    expect(counts()).toEqual(["Planning3", "Building3", "Landed2"])
    expect(within(plansPanel()).getByRole("region", { name: "Decide" })).toBeInTheDocument()
    cleanup()

    await renderPanel("mine", ["my-thread"])
    expect(scope("Global")).toHaveAttribute("aria-pressed", "true")
  })
})

describe("fast-lane cards in the overview", () => {
  const RUNNING = taskRow()
  const NOW = new Date("2026-12-16T12:00:00.000Z")
  const renderBrainstorm = (openAgentWindow = vi.fn()) => render(
    <AgentWindowContext.Provider value={openAgentWindow}>
      <BrainstormWithPage brainstormRef={REF} origin={null} />
    </AgentWindowContext.Provider>,
  )
  const answerWith = (tasks: unknown[]) => api.callFactory.mockImplementation(async (action: string) => {
    if (action === "tasks.list") return { tasks }
    return ANSWER_SAMPLES["brainstorm.get"]
  })

  beforeEach(() => { vi.useFakeTimers({ toFake: ["Date"], now: NOW }) })
  afterEach(() => { vi.useRealTimers() })

  it("lists a running task under Building with its label, state, cost and coder, which opens the agent window", async () => {
    const openAgentWindow = vi.fn()
    answerWith([RUNNING])
    renderBrainstorm(openAgentWindow)

    const card = await screen.findByRole("group", { name: RUNNING.title })
    expect(within(screen.getByRole("region", { name: "Building" })).getByRole("group", { name: RUNNING.title })).toBe(card)
    expect(card).toHaveTextContent("fast lane")
    expect(card).toHaveTextContent("working")
    fireEvent.click(within(card).getByRole("button", { name: /coder/ }))
    expect(openAgentWindow).toHaveBeenCalledWith(`coder:${RUNNING.id}`)
  })

  it("leaves a waiting task's question out of its card and Decide, and lists a merged one under Landed", async () => {
    const waiting = { ...RUNNING, id: "w1", title: "Waits", state: "waiting_answer", question: "Which branch?" }
    const merged = taskRow({ id: "m1", title: "Merged", state: "done", merged: "abc", at: "2026-12-15T10:00:00.000Z" })
    answerWith([waiting, merged])
    renderBrainstorm()

    const waitingCard = await screen.findByRole("group", { name: "Waits" })
    expect(waitingCard).not.toHaveTextContent("Which branch?")
    expect(within(waitingCard).queryByRole("button", { name: "Question waits · Decide" })).toBeNull()
    expect(screen.queryByRole("button", { name: /Which branch\?/ })).toBeNull()
    const landed = screen.getByRole("region", { name: "Landed" })
    fireEvent.click(within(landed).getByRole("button", { name: /Landed/ }))
    expect(within(landed).getByRole("group", { name: "Merged" })).toBeInTheDocument()
  })
})

it("offers to stop a plan being built and to delete a landed one, each after a question", async () => {
  render(<FactorySidebar brainstormRef={REF} isFactorySession={false} origin="session-1" isShown onOpenItem={vi.fn()} {...NOTHING_OPEN} />)
  const building = within(await screen.findByRole("group", { name: "building-plan" }))
  expect(building.queryByRole("button", { name: /^(Rename|Delete)$/ })).toBeNull()
  fireEvent.click(building.getByRole("button", { name: "Stop" }))
  expect(api.callFactory).not.toHaveBeenCalledWith("plans.stop", expect.anything(), expect.anything())
  fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Stop" }))
  await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("plans.stop", { repo: REF.repo, plan: "pB" }, { origin: "session-1" }))

  fireEvent.click(groupToggle("Landed"))
  const landed = within(screen.getByRole("group", { name: "landed-plan" }))
  expect(landed.queryByRole("button", { name: "Stop" })).toBeNull()
  expect(landed.getByRole("button", { name: "Delete" })).toBeInTheDocument()
})

it("offers changes to a plan only to a session, and says how to get them otherwise", async () => {
  const buttons = () => screen.queryAllByRole("button", { name: /^(Rename|Delete|Park|Unpark|Approve|Withdraw approval)$/ })
  await renderPanel(null)
  await waitFor(() => expect(screen.getAllByText("building-plan").length).toBeGreaterThan(0))
  expect(buttons()).toEqual([])
  expect(screen.getByText(/Send a first message/)).toBeInTheDocument()
  cleanup()
  render(<FactorySidebar brainstormRef={REF} isFactorySession={false} origin="session-1" isShown onOpenItem={vi.fn()} {...NOTHING_OPEN} />)
  await waitFor(() => expect(buttons().length).toBeGreaterThan(0))
  expect(screen.queryByText(/Send a first message/)).toBeNull()
})
