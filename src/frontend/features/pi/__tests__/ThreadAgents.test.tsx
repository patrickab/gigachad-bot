// The one list of a thread's agents: what counts as at work or finished, what stays on top, and what a press does.
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import type { FactoryAgentRow, FactoryWaveRow } from "@/lib/domain/factory"
import type { Subagent } from "@/lib/domain/threads"
import { AgentList, AgentsPopover, listedFactoryAgents, type ListedAgent } from "../ThreadAgents"

const core = vi.hoisted(() => ({ rows: {} as Record<string, FactoryAgentRow[]>, subagents: [] as Subagent[], listeners: new Set<() => void>() }))
const callFactory = vi.hoisted(() => vi.fn(async (_action: string, { origin }: { origin: string }) => {
  const sample = ANSWER_SAMPLES["waves.list"]
  return { version: sample.version, agents: { ...sample.agents, rows: core.rows[origin] ?? [] } }
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), callFactory }))
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: (listener: () => void) => {
  core.listeners.add(listener)
  return () => { core.listeners.delete(listener) }
} }))
vi.mock("../ThreadSubagents", async (importOriginal) => ({ ...await importOriginal<typeof import("../ThreadSubagents")>(), useThreadSubagents: () => core.subagents }))

const SUBAGENT: Subagent = {
  id: "s1", title: "Look", model: "anthropic/claude-opus-5-6", state: "running", createdAt: "2027-01-01T00:00:00Z", endedAt: null, error: null,
}
const ROW: FactoryAgentRow = {
  ...ANSWER_SAMPLES["waves.list"].agents.rows[0], id: "coder:t1", type: "coder", wave: "w1", plan: null, active: false, status: "done", description: "fix(ui): keep the width",
  agent: { tier: "small", model: "anthropic/claude-sonnet-5-6", thinking: "medium" },
}
const WAVES = [{ id: "w1", title: "feat: the wave" }] as FactoryWaveRow[]

const agent = (title: string, state: ListedAgent["state"], more: Partial<ListedAgent> = {}): ListedAgent => ({
  id: title, kind: "subagents", state, title, type: null, model: "opus-5-6", startedAt: "2027-01-01T00:00:00Z", ...more,
})
const isShown = (title: string) => screen.queryByText(title) !== null

describe("listedFactoryAgents", () => {
  it.each([
    ["done", "finished"],
    ["cancelled", "cancelled"],
    ["failed", "failed"],
    ["blocked", "failed"],
    ["interrupted", "failed"],
    ["queued", "waiting"],
    ["waiting_answer", "waiting"],
    ["reviewing", "waiting"],
    ["merging", "waiting"],
    ["idle", undefined],
  ])("lists an agent at rest whose status is %s as %s", (status, state) => {
    expect(listedFactoryAgents([], [{ ...ROW, status }], WAVES)[0]?.state).toBe(state)
  })

  it("lists an agent once while the slower read still holds it under another state", () => {
    const listed = listedFactoryAgents([{ ...ROW, active: true, status: "running" }], [ROW], WAVES)
    expect(listed.map(({ state }) => state)).toEqual(["running"])
  })

  it("keeps an agent that just ended at work until the slower read tells how it ended", () => {
    expect(listedFactoryAgents([], [{ ...ROW, active: true, status: "running" }], WAVES).map(({ state }) => state)).toEqual(["running"])
  })

  it.each([
    ["coder", "fix(ui): keep the width"],
    ["orchestrator", "feat: the wave"],
    ["reviewer", "feat: the wave"],
  ] as const)("names a %s by what it works on", (type, title) => {
    expect(listedFactoryAgents([], [{ ...ROW, type }], WAVES)[0].title).toBe(title)
  })
})

describe("AgentList", () => {
  it("keeps failed agents on top and folds the finished and cancelled ones while something is listed above", () => {
    render(<AgentList agents={[agent("works", "running"), agent("broke", "failed"), agent("ended", "finished"), agent("stopped", "cancelled")]} />)
    expect(["works", "broke", "ended", "stopped"].map(isShown)).toEqual([true, true, false, false])
    fireEvent.click(screen.getByRole("button", { name: "2 finished" }))
    expect(["ended", "stopped"].map(isShown)).toEqual([true, true])
  })

  it("opens the fold by itself once all are finished", () => {
    const { rerender } = render(<AgentList agents={[agent("first", "finished"), agent("second", "running")]} />)
    expect(isShown("first")).toBe(false)
    rerender(<AgentList agents={[agent("first", "finished"), agent("second", "finished")]} />)
    expect(["first", "second"].map(isShown)).toEqual([true, true])
  })

  it("divides subagents and factory agents, each newest first", () => {
    render(<AgentList agents={[
      agent("old", "running"), agent("new", "running", { startedAt: "2027-01-01T01:00:00Z" }), agent("coder", "running", { kind: "factory" }),
    ]} />)
    const titlesOf = (kind: string) => within(screen.getByRole("region", { name: kind })).getAllByRole("button").map((row) => row.querySelector("[title]:not([role])")?.textContent)
    expect(titlesOf("subagents")).toEqual(["new", "old"])
    expect(titlesOf("factory")).toEqual(["coder"])
  })

  it("unfolds what a subagent has to show and opens a factory agent's page", () => {
    const openPage = vi.fn()
    render(<AgentList onOpenFactoryAgent={openPage} agents={[
      agent("broke", "failed", { details: "the reason" }), agent("coder", "running", { kind: "factory", id: "coder:t1" }),
    ]} />)
    fireEvent.click(screen.getByText("broke"))
    expect(isShown("the reason")).toBe(true)
    fireEvent.click(screen.getByText("coder"))
    expect(openPage).toHaveBeenCalledWith("coder:t1")
  })
})

describe("AgentsPopover", () => {
  const ACTIVE = { ...ROW, id: "coder:t2", active: true, status: "running", description: "still works" }
  /** Each test reads sessions of its own, as their answers are shared by id. */
  let sessionCount = 0
  let origins: string[]
  const popover = (activeAgents: FactoryAgentRow[]) => <AgentsPopover threadId="t" factory={{ activeAgents, waves: WAVES, agentOrigins: origins }} />
  const notify = () => act(() => core.listeners.forEach((listener) => listener()))
  const settle = () => act(async () => { await new Promise((resolve) => setTimeout(resolve)) })

  beforeEach(() => {
    sessionCount += 1
    origins = [`own${sessionCount}`, `thread${sessionCount}`]
    core.rows = { [origins[0]]: [ROW], [origins[1]]: [{ ...ROW, id: "scout:s1", type: "scout", status: "failed", description: "look around" }] }
    core.subagents = []
    callFactory.mockClear()
  })

  it("counts those at work and reads the others only once opened", async () => {
    core.subagents = [SUBAGENT]
    render(popover([ACTIVE]))
    await settle()
    expect(callFactory).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "2 agents working" }))
    expect(await screen.findByText("look around")).toBeTruthy()
    expect(screen.getByRole("button", { name: "1 finished" })).toBeTruthy()
  })

  it("counts the ended ones of every session id once none works", async () => {
    render(popover([]))
    expect(await screen.findByRole("button", { name: "2 agents ended" })).toBeTruthy()
  })

  it("tells of agents that only wait", async () => {
    core.rows[origins[0]] = [{ ...ROW, status: "waiting_answer" }]
    render(popover([]))
    expect(await screen.findByRole("button", { name: "1 agents waiting" })).toBeTruthy()
  })

  it("says when the ended ones could not be read", async () => {
    callFactory.mockRejectedValueOnce(new Error("factory is away"))
    render(popover([ACTIVE]))
    fireEvent.click(screen.getByRole("button", { name: "1 agents working" }))
    expect(await screen.findByText(/could not be read: factory is away/)).toBeTruthy()
  })

  it("reads at once how an agent ended that left the faster read", async () => {
    core.rows = { [origins[0]]: [ACTIVE] }
    const { rerender } = render(popover([ACTIVE]))
    fireEvent.click(screen.getByRole("button", { name: "1 agents working" }))
    await settle()
    // The read it causes begins the rest
    notify()
    await settle()
    core.rows = { [origins[0]]: [{ ...ACTIVE, active: false, status: "blocked" }] }
    notify()
    rerender(popover([]))
    expect(screen.getByText("still works")).toBeTruthy()
    expect(await screen.findByRole("img", { name: "Failed" })).toBeTruthy()
  })
})
