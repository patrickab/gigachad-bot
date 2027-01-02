// Tests of the tree below an open plan: it tells the same of the work as the graph and the pages.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen, within } from "@testing-library/react"
import type { AgentType } from "agent-factory/answers"
import { stubFakeSocket } from "@/__tests__/fakeSocket"
import type { Brainstorm } from "@/lib/domain/brainstorm"

const api = vi.hoisted(() => ({ callFactory: vi.fn(), loadFileViewerText: vi.fn(), writeRootFile: vi.fn(), listDecided: vi.fn(async () => []), updateUserSettings: vi.fn(async () => ({})) }))
vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { brainstormOf, graphNode, idea, plan, REF, specification, workNode } from "./brainstormBuilders"
import { BrainstormWithPage } from "./brainstormWithPage"

const agentNode = (role: AgentType, holderId: string, span: { start: string; end: string | null } | null) => graphNode("agent", `${role}:${holderId}`, [holderId], {
  span, agent: { role, tier: "big", model: null, thinking: null, cacheShare: null, handle: `${role}:${holderId}`, sessionIds: [] },
})
const HOUR = (hour: number) => `2026-01-01T${String(hour).padStart(2, "0")}:00:00.000Z`

/** A merged goal, one whose task lost its runner, and one that waits for cores. The brainstorm's own states know neither. */
const BRAINSTORM: Brainstorm = {
  ...brainstormOf(
    {
      plan: [plan("p", { plan_name: "big-plan", factory_plans: ["repo/big-plan"] })],
      specification: [
        specification("sWaiting", "big-plan", { title: "feat(ui): wait for cores" }),
        specification("sShared", "big-plan", { title: "feat(ui): share the wave" }),
        specification("sStuck", "big-plan", { title: "fix(api): stand still" }),
        specification("sMerged", "big-plan", { title: "feat(db): be merged" }),
      ],
    },
    [
      graphNode("wave", "wWaiting", ["sWaiting", "sShared"], { state: "building", span: { start: HOUR(3), end: null } }),
      graphNode("wave", "wStuck", ["sStuck"], { state: "building", span: { start: HOUR(2), end: null } }),
      graphNode("wave", "wMerged", ["sMerged"], { state: "merged", span: { start: HOUR(1), end: HOUR(2) } }),
      graphNode("wave", "wCancelled", ["sMerged"], { state: "cancelled", span: { start: HOUR(5), end: HOUR(6) } }),
      graphNode("task", "tWaiting", ["wWaiting"], { state: "working" }),
      graphNode("task", "tStuck", ["wStuck"], { state: "working" }),
      agentNode("coder", "tWaiting", { start: HOUR(3), end: HOUR(4) }),
      agentNode("reviewer", "wWaiting", null),
      graphNode("task", "tMerged", ["wMerged"], { state: "done", commit: { hash: "abc1234567", title: "feat(db): store it" } }),
    ],
    { p: "building", sWaiting: "building", sShared: "building", sStuck: "building", sMerged: "landed" },
  ),
  work: {
    nodes: [
      workNode("plan", "p", null, "stuck", { title: "big-plan", progress: { done: 1, total: 3 } }),
      workNode("wave", "wWaiting", "p", "running", { progress: { done: 0, total: 1 } }),
      workNode("wave", "wStuck", "p", "stuck", { why: "its runner ended", progress: { done: 0, total: 1 } }),
      workNode("wave", "wMerged", "p", "done", { progress: { done: 1, total: 1 } }),
      workNode("wave", "wCancelled", "p", "cancelled"),
      workNode("task", "tWaiting", "wWaiting", "waiting", { title: "feat(ui): queue" }),
      workNode("task", "tStuck", "wStuck", "stuck", { title: "fix(api): lost", why: "its runner ended" }),
      workNode("task", "tMerged", "wMerged", "done", { title: "feat(db): store it" }),
    ],
  },
}

beforeEach(() => {
  stubFakeSocket()
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "brainstorm.get") return BRAINSTORM
    throw new Error("not served")
  })
})
afterEach(() => vi.unstubAllGlobals())

const renderTree = async () => {
  render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
  return screen.findByRole("group", { name: "Work of big-plan" })
}
const rowOf = (tree: HTMLElement, id: string) => {
  const row = tree.querySelector<HTMLElement>(`[data-part="${id}"]`)
  if (!row) throw new Error(`no row of ${id}`)
  return row
}

describe("a plan beside its records", () => {
  beforeEach(() => {
    const records = {
      idea: [idea("i", { title: "Origin" })],
      plan: [
        plan("p", { plan_name: "waiting-plan", factory_plans: ["repo/waiting-plan"], from: ["i"] }),
        plan("q", { plan_name: "running-plan", factory_plans: ["repo/running-plan"] }),
      ],
      specification: [specification("sP", "waiting-plan"), specification("sQ", "running-plan"), specification("sOpen", "running-plan")],
    }
    const graphNodes = [
      agentNode("architect", "p", { start: HOUR(1), end: HOUR(2) }),
      graphNode("wave", "wBlocked", ["sQ"], { state: "blocked" }), graphNode("wave", "wDone", ["sQ"], { state: "merged" }),
    ]
    const work = { nodes: [
      workNode("plan", "p", null, "waiting"), workNode("plan", "q", null, "running"),
      workNode("wave", "wBlocked", "q", "stuck"), workNode("wave", "wDone", "q", "done"),
    ] }
    api.callFactory.mockResolvedValue({ ...brainstormOf(records, graphNodes), work })
    render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
  })

  it("reads the same in the tree and on its idea's page", async () => {
    expect(within(await screen.findByRole("group", { name: "waiting-plan" })).getAllByLabelText("Waiting").length).toBeGreaterThan(0)
    fireEvent.click(within(screen.getByRole("region", { name: "Ideas" })).getAllByRole("button")[0])
    fireEvent.click(screen.getByRole("button", { name: "Origin" }))
    expect(within(screen.getByRole("article", { name: "Origin" })).getByLabelText("Waiting")).toBeInTheDocument()
  })

  it("counts a goal as landed whose blocked wave a merged one replaced", async () => {
    expect(await screen.findByText("1/2 landed")).toBeInTheDocument()
  })
})

describe("the tree of a plan's work", () => {
  it.each([
    ["a task whose runner ended", "tStuck", "Blocked"], ["its goal", "sStuck", "Blocked"],
    ["a task that waits", "tWaiting", "Waiting"], ["a goal whose work only waits", "sWaiting", "Waiting"],
    ["a merged goal with a later wave cancelled", "sMerged", "Finished"],
  ])("gives %s the state the graph gives it", async (_name, id, state) => {
    const tree = await renderTree()
    expect(within(rowOf(tree, id)).getByLabelText(state)).toBeInTheDocument()
  })

  it("says below a goal that stands still why it does", async () => {
    const tree = await renderTree()
    expect(rowOf(tree, "sStuck")).toHaveTextContent("its runner ended")
  })

  it("shows the agents that started with their size and role", async () => {
    const tree = await renderTree()
    expect(within(tree).getByText("coder").parentElement).toHaveTextContent("bigcoder")
    expect(within(tree).queryByText("reviewer")).toBeNull()
  })

  it("lists what merged first, then the rest by its start", async () => {
    const tree = await renderTree()
    const goalIds = [...tree.querySelectorAll("[data-part^=s]")].map((row) => row.getAttribute("data-part"))
    expect(goalIds).toEqual(["sMerged", "sStuck", "sWaiting", "sShared"])
  })

  it("lists the tasks of a wave that serves several goals once, below the first", async () => {
    const tree = await renderTree()
    expect(tree.querySelectorAll("[data-part=tWaiting]")).toHaveLength(1)
  })

  it("starts a merged goal closed and shows its tasks with their commit once opened, each opening its page", async () => {
    const tree = await renderTree()
    expect(tree.querySelector("[data-part=tMerged]")).toBeNull()

    fireEvent.click(within(tree).getByRole("button", { name: "Tasks of be merged" }))
    const task = rowOf(tree, "tMerged")
    expect(task).toHaveTextContent("abc1234567")
    fireEvent.click(within(task).getByRole("button"))
    expect(within(rowOf(tree, "tMerged")).getByRole("button")).toHaveAttribute("aria-current", "true")
    expect(screen.getByRole("article", { name: "Store it" })).toBeInTheDocument()
  })
})
