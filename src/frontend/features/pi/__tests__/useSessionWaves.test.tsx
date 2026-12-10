import type { Brainstorm } from "@/lib/domain/brainstorm"
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, render, waitFor } from "@testing-library/react"
import type { FactoryTask, FactoryWave, FactoryWaveList } from "@/lib/domain/factory"

const api = vi.hoisted(() => ({ callFactory: vi.fn() }))

vi.mock("@/lib/backend/api", () => api)
vi.mock("@/features/pi/piSocket", () => ({ observePiSocket: () => () => {} }))

import { taskModels, useSessionWaves, type SessionFactory } from "../useSessionWaves"

afterEach(() => {
  cleanup()
  api.callFactory.mockReset()
  vi.unstubAllGlobals()
})

const STORE_KEY = "gigachad:session-waves:me"

const wave = { id: "w1", repo: "/git/repo", tag: "p/w1", origin: "me", stage: "building", tasks: [] } as unknown as FactoryWave

const LIST: FactoryWaveList = {
  waves: [wave],
  orchestrators: [{ wave: "w1", tag: "p/w1", plan: "team/plan", tier: "big", usage: null, context: null, time: 0, doing: null, contracts: [], tasks: [], questions: [] }],
  plans: [{ plan: "team/plan", architect: null, usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0 }, agents: [] }],
  tree: {
    header: { active: 1, cost: 1.25, costPerTask: null, timePerTask: null, allInCostPerTask: null, planTimePerTask: null, averagedPlans: 0 },
    now: [{ id: "now/wave:w1", kind: "wave", mark: "working", time: 1000, context: null, tier: null, count: null, type: "wave", name: "w1", description: "grouped tree", prefix: "feat(ui)", step: "building", facts: [], cost: 1.25, status: "building", open: true, detail: null, map: null, rows: [] }],
    plans: [],
    history: [],
  },
  agents: { rows: [], foot: [] },
}

/** The same answer as an older build stored it: a flat tree of `rows` with the old header. */
const OLD_SHAPE_LIST = {
  ...LIST,
  tree: { header: { time: 1000, count: { done: 0, total: 1, of: "waves" }, cost: 1.25, active: 1, tasks: 0, costPerTask: null, timePerTask: null }, rows: LIST.tree.now },
}

/** Renders the hook for session `me`, its latest result in `latest.current`. */
function renderHook(): { current: SessionFactory | null } {
  const latest: { current: SessionFactory | null } = { current: null }
  function Probe() {
    latest.current = useSessionWaves("me")
    return null
  }
  render(<Probe />)
  return latest
}

function stubStorage(stored: string | null) {
  vi.stubGlobal("localStorage", { getItem: (key: string) => (key === STORE_KEY ? stored : null), setItem: () => {}, removeItem: () => {} })
}

/** A working store holding `entries`; returns the entries it holds as they change. */
function stubWritableStorage(entries: Record<string, string> = {}): Record<string, string> {
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => entries[key] ?? null,
    setItem: (key: string, value: string) => { entries[key] = value },
    removeItem: (key: string) => { delete entries[key] },
  })
  return entries
}

describe("useSessionWaves", () => {
  it("keeps the whole waves.list answer of its session and never asks sessions.cost", async () => {
    api.callFactory.mockImplementation(async (action: string) => (action === "waves.list" ? LIST : action === "decisions.list" ? { decisions: [] } : { tasks: [] }))
    const result = renderHook()
    await waitFor(() => expect(result.current?.tree).toEqual(LIST.tree))
    const listCalls = api.callFactory.mock.calls.filter(([action]) => action === "waves.list")
    expect(listCalls).toEqual([["waves.list", { origin: "me" }]])
    expect(result.current).toMatchObject({ waves: LIST.waves, agents: LIST.agents, orchestrators: LIST.orchestrators, plans: LIST.plans })
    expect(api.callFactory.mock.calls.some(([action]) => action === "sessions.cost")).toBe(false)
  })

  it.each([
    ["a whole stored list", JSON.stringify(LIST), true],
    ["an array of waves of an older build", JSON.stringify([wave]), false],
    ["a list with the old flat tree", JSON.stringify(OLD_SHAPE_LIST), false],
    ["broken JSON", "{", false],
    ["nothing", null, false],
  ])("shows %s until the first read answers", (_name, stored, isShown) => {
    stubStorage(stored)
    api.callFactory.mockImplementation(() => new Promise(() => {}))
    const result = renderHook()
    if (isShown) expect(result.current).toMatchObject({ waves: LIST.waves, tree: LIST.tree })
    else expect(result.current).toMatchObject({ waves: [], tree: null, agents: null })
  })
})

describe("useSessionWaves store", () => {
  it("stores an answer of the grouped tree and shows it early on the next mount", async () => {
    const stored = stubWritableStorage()
    api.callFactory.mockImplementation(async (action: string) => (action === "waves.list" ? LIST : action === "decisions.list" ? { decisions: [] } : { tasks: [] }))
    renderHook()
    await waitFor(() => expect(stored[STORE_KEY]).toBeDefined())
    cleanup()
    api.callFactory.mockImplementation(() => new Promise(() => {}))
    expect(renderHook().current).toMatchObject({ waves: LIST.waves, tree: LIST.tree })
  })

  it("removes the stored entry when every group, the waves and the brainstorm are empty", async () => {
    const stored = stubWritableStorage({ [STORE_KEY]: JSON.stringify(LIST) })
    const empty: FactoryWaveList = { ...LIST, waves: [], tree: { ...LIST.tree, now: [] } }
    api.callFactory.mockImplementation(async (action: string) => (action === "waves.list" ? empty : action === "decisions.list" ? { decisions: [] } : { tasks: [] }))
    renderHook()
    await waitFor(() => expect(stored[STORE_KEY]).toBeUndefined())
  })
})

describe("useSessionWaves brainstorm", () => {
  const BRAINSTORM: Brainstorm = {
    repo: "/git/repo",
    store: "repo/brainstorm",
    logs: {
      idea: { seq: 0, items: [] }, question: { seq: 0, items: [] }, decision: { seq: 0, items: [] },
      plan: { seq: 0, items: [] }, specification: { seq: 0, items: [] },
    point: { seq: 0, items: [] }, feedback: { seq: 0, items: [] },
    },
    graph: { nodes: [], roots: [] },
  }
  const BRAINSTORM_LIST: FactoryWaveList = { ...LIST, waves: [], tree: { ...LIST.tree, now: [] }, brainstorm: BRAINSTORM }

  it.each([
    ["with a brainstorm", BRAINSTORM_LIST, { repo: "/git/repo", store: "repo/brainstorm" }],
    ["without a brainstorm field", LIST, null],
  ])("exposes the brainstorm of an answer %s", async (_name, answer, brainstormRef) => {
    const stored = stubWritableStorage()
    api.callFactory.mockImplementation(async (action: string) => (action === "waves.list" ? answer : action === "decisions.list" ? { decisions: [] } : { tasks: [] }))
    const result = renderHook()
    await waitFor(() => expect(result.current?.tree).toEqual(answer.tree))
    expect(result.current?.brainstorm).toEqual(brainstormRef)
    expect(JSON.parse(stored[STORE_KEY]).brainstorm ?? null).toEqual(answer.brainstorm ?? null)
  })
})

describe("useSessionWaves failed reads", () => {
  const answerWith = (waveList: unknown) => async (action: string) => {
    if (action === "waves.list") {
      if (waveList instanceof Error) throw waveList
      return waveList
    }
    return action === "decisions.list" ? { decisions: [] } : { tasks: [] }
  }

  it.each([
    ["a failed call", new Error("502 upstream"), "waves.list failed: 502 upstream"],
    ["an answer of an unknown shape", { waves: [], brainstorm: { repo: "/r", store: "r/b" } }, "waves.list answered an unknown shape"],
  ])("reports %s and keeps the stored list", async (_name, answer, message) => {
    stubStorage(JSON.stringify(LIST))
    vi.spyOn(console, "error").mockImplementation(() => {})
    api.callFactory.mockImplementation(answerWith(answer))
    const result = renderHook()
    await waitFor(() => expect(result.current?.error).toContain(message))
    expect(result.current).toMatchObject({ waves: LIST.waves, brainstorm: null })
  })

  it("clears the error after a good read", async () => {
    stubStorage(null)
    api.callFactory.mockImplementation(answerWith(LIST))
    const result = renderHook()
    await waitFor(() => expect(result.current?.tree).toEqual(LIST.tree))
    expect(result.current?.error).toBeNull()
  })
})

describe("taskModels", () => {
  it("names each task's coder model without its provider", () => {
    const listed = [
      { id: "t-a", settings: { models: { coder: "anthropic/claude-opus-5-5" } } },
      { id: "t-b", settings: { models: { coder: "x/y/z" } } },
      { id: "t-c", settings: { models: {} } },
      { id: "t-d", settings: null },
    ] as unknown as FactoryTask[]
    expect(taskModels(listed)).toEqual({ "t-a": "claude-opus-5-5", "t-b": "z" })
  })
})
