// Tests of `useSessionWaves`: the waves.list answer it exposes, the early display from `localStorage` and the bounds of
// that store, one read and one stored entry for several hooks, the brainstorm and the task models. The factory API and the
// change notices are stubbed; each call answers a new object, as a parsed response does.
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, render, waitFor } from "@testing-library/react"
import type { FactoryAgentRow, FactoryWave, FactoryWaveList } from "@/lib/domain/factory"

const api = vi.hoisted(() => ({ callFactory: vi.fn() }))
const notices = vi.hoisted(() => ({ listeners: new Set<() => unknown>() }))

vi.mock("@/lib/client/api", () => ({
  callFactory: async (...call: unknown[]) => structuredClone(await api.callFactory(...call)),
}))
vi.mock("@/lib/client/streams/factoryChanges", () => ({
  observeFactoryChanges: (listener: () => unknown) => {
    notices.listeners.add(listener)
    return () => notices.listeners.delete(listener)
  },
}))

import { MAX_STORED_ANSWER_CHARS, MAX_STORED_SESSIONS, taskModels, useSessionWaves, type SessionFactory } from "../useSessionWaves"

afterEach(() => {
  cleanup()
  api.callFactory.mockReset()
  vi.unstubAllGlobals()
})

const STORE_KEY = "gigachad:session-waves:me"

const SAMPLE = ANSWER_SAMPLES["waves.list"]
const wave: FactoryWave = { ...SAMPLE.waves[0], id: "w1", repo: "/git/repo", tag: "p/w1", origin: "me", stage: "building", tasks: [] }

const LIST: FactoryWaveList = {
  waves: [wave],
  orchestrators: [{ wave: "w1", tag: "p/w1", plan: "team/plan", agent: null, usage: null, context: null, time: 0, doing: null, contracts: [], tasks: [], questions: [] }],
  plans: [{ ...SAMPLE.plans[0], plan: "team/plan", architect: null, usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0 }, agents: [] }],
  tree: {
    header: { active: 1, cost: 1.25, perTask: { window: { kind: "all" }, plans: 0, tasks: 0, cost: null, allInCost: null, time: null, throughput: null } },
    now: [{ ...SAMPLE.tree.now[0], id: "now/wave:w1", kind: "wave", mark: "working", time: 1000, context: null, tier: null, count: null, type: "wave", name: "w1", description: "grouped tree", prefix: "feat(ui)", step: "building", facts: [], cost: 1.25, status: "building", open: true, detail: null, map: null, rows: [] }],
    plans: [],
    history: [],
    unknown: [],
  },
  agents: { rows: [], window: { kind: "all" }, foot: [], totals: [] },
  brainstormRef: null,
  brainstorm: null,
}

/** The same answer as an older build stored it: a flat tree of `rows` with the old header. */
const OLD_SHAPE_LIST = {
  ...LIST,
  tree: { header: { time: 1000, count: { done: 0, total: 1, of: "waves" }, cost: 1.25, active: 1, tasks: 0, costPerTask: null, timePerTask: null }, rows: LIST.tree.now },
}

/** Renders the hook for session `sessionId`, its latest result in `latest.current`. */
function renderHook(sessionId = "me"): { current: SessionFactory | null } {
  const latest: { current: SessionFactory | null } = { current: null }
  function Probe() {
    latest.current = useSessionWaves(sessionId)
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
    key: (index: number) => Object.keys(entries)[index] ?? null,
    get length() { return Object.keys(entries).length },
  })
  return entries
}

const answerOf = (action: string, list: FactoryWaveList) => (action === "waves.list" ? list : action === "decisions.list" ? { decisions: [] } : { tasks: [] })

describe("useSessionWaves", () => {
  it("keeps the whole waves.list answer of its session and never asks sessions.cost", async () => {
    api.callFactory.mockImplementation(async (action: string) => (action === "waves.list" ? LIST : action === "decisions.list" ? { decisions: [] } : { tasks: [] }))
    const result = renderHook()
    await waitFor(() => expect(result.current?.tree).toEqual(LIST.tree))
    const listCalls = api.callFactory.mock.calls.filter(([action]) => action === "waves.list")
    expect(listCalls).toEqual([["waves.list", { origin: "me", brief: true }]])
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

describe("several hooks of one session", () => {
  it("cost one read per notice, whose answer all show and which is stored once", async () => {
    const entries = stubWritableStorage()
    const setItem = vi.spyOn(localStorage, "setItem")
    const storedCount = () => setItem.mock.calls.filter(([key]) => key === STORE_KEY).length
    const readCount = () => api.callFactory.mock.calls.length
    api.callFactory.mockResolvedValue(LIST)
    const hooks = [renderHook(), renderHook(), renderHook()]
    await waitFor(() => expect(hooks.map((hook) => hook.current?.tree)).toEqual([LIST.tree, LIST.tree, LIST.tree]))
    expect([readCount(), storedCount()]).toEqual([1, 1])

    const changed: FactoryWaveList = { ...LIST, waves: [{ ...wave, id: "w2" }] }
    api.callFactory.mockResolvedValue(changed)
    act(() => notices.listeners.forEach((listener) => { void listener() }))
    await waitFor(() => expect(hooks.map((hook) => hook.current?.waves[0].id)).toEqual(["w2", "w2", "w2"]))
    expect([readCount(), storedCount()]).toEqual([2, 2])
    expect(JSON.parse(entries[STORE_KEY]).waves[0].id).toBe("w2")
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

  it("keeps the answers of the newest sessions only, dropping older and leftover entries", async () => {
    const stored = stubWritableStorage({ "gigachad:session-waves:leftover": JSON.stringify(LIST), "gigachad:draft:pi:s0": "kept" })
    api.callFactory.mockImplementation(async (action: string) => answerOf(action, LIST))
    const sessionIds = Array.from({ length: MAX_STORED_SESSIONS + 1 }, (_, index) => `s${index}`)
    for (const sessionId of sessionIds) {
      renderHook(sessionId)
      await waitFor(() => expect(stored[`gigachad:session-waves:${sessionId}`]).toBeDefined())
      cleanup()
    }
    const storedAnswers = Object.keys(stored).filter((key) => key.startsWith("gigachad:session-waves:")).sort()
    expect(storedAnswers).toEqual(sessionIds.slice(1).map((id) => `gigachad:session-waves:${id}`))
    expect(stored["gigachad:draft:pi:s0"]).toBe("kept")
  })

  it("does not store an answer too large for the quota, and drops its older entry", async () => {
    const stored = stubWritableStorage({ [STORE_KEY]: JSON.stringify(LIST) })
    const longRow = { ...LIST.tree.now[0], description: "x".repeat(MAX_STORED_ANSWER_CHARS) }
    const huge: FactoryWaveList = { ...LIST, tree: { ...LIST.tree, now: [longRow] } }
    api.callFactory.mockImplementation(async (action: string) => answerOf(action, huge))
    const result = renderHook()
    await waitFor(() => expect(result.current?.tree).toEqual(huge.tree))
    expect(stored[STORE_KEY]).toBeUndefined()
  })
})

describe("useSessionWaves brainstorm", () => {
  const BRAINSTORM_REF = { repo: "/git/repo", store: "repo/brainstorm" }
  const BRAINSTORM_LIST: FactoryWaveList = { ...LIST, waves: [], tree: { ...LIST.tree, now: [] }, brainstormRef: BRAINSTORM_REF }

  it.each([
    ["with a brainstorm", BRAINSTORM_LIST, BRAINSTORM_REF],
    ["without a brainstorm", LIST, null],
  ])("exposes the brainstorm of an answer %s", async (_name, answer, brainstormRef) => {
    const stored = stubWritableStorage()
    api.callFactory.mockImplementation(async (action: string) => (action === "waves.list" ? answer : action === "decisions.list" ? { decisions: [] } : { tasks: [] }))
    const result = renderHook()
    await waitFor(() => expect(result.current?.tree).toEqual(answer.tree))
    expect(result.current?.brainstorm).toEqual(brainstormRef)
    expect(JSON.parse(stored[STORE_KEY]).brainstormRef).toEqual(answer.brainstormRef)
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
    ["an answer of an unknown shape", { waves: [], brainstorm: { repo: "/r", store: "r/b" } }, "waves.list: orchestrators is missing"],
  ])("reports %s and keeps the stored list", async (_name, answer, message) => {
    stubStorage(JSON.stringify(LIST))
    vi.spyOn(console, "error").mockImplementation(() => {})
    api.callFactory.mockImplementation(answerWith(answer))
    const result = renderHook()
    await waitFor(() => expect(result.current?.error).toContain(message))
    expect(result.current).toMatchObject({ waves: LIST.waves, brainstorm: null })
  })

  it("reports an answer of a newer version as the parser's line and keeps the last good answer", async () => {
    stubWritableStorage()
    vi.spyOn(console, "error").mockImplementation(() => {})
    let waveList: unknown = LIST
    api.callFactory.mockImplementation((action: string) => answerWith(waveList)(action))
    const result = renderHook()
    await waitFor(() => expect(result.current?.tree).toEqual(LIST.tree))

    waveList = { ...LIST, version: 2 }
    act(() => result.current?.refresh())
    await waitFor(() => expect(result.current?.error).toBe("waves.list: answer version 2, this frontend knows 1: the frontend is older than the factory"))
    expect(result.current).toMatchObject({ waves: LIST.waves, tree: LIST.tree })
  })

  it("drops a stored answer the parser rejects and removes its entry", () => {
    const stored = stubWritableStorage({ [STORE_KEY]: JSON.stringify({ ...LIST, version: 2 }) })
    vi.spyOn(console, "error").mockImplementation(() => {})
    api.callFactory.mockImplementation(() => new Promise(() => {}))
    expect(renderHook().current).toMatchObject({ waves: [], tree: null })
    expect(stored[STORE_KEY]).toBeUndefined()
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
  it("names each task's coder model without its provider, from its coder's launch", () => {
    const launch = (model: string) => ({ tier: "big" as const, model, thinking: null })
    const coderRow = SAMPLE.agents.rows[0]
    const rows: FactoryAgentRow[] = [
      { ...coderRow, type: "coder", task: "t-a", agent: launch("anthropic/claude-opus-5-5") },
      { ...coderRow, type: "coder", task: "t-b", agent: launch("x/y/z") },
      { ...coderRow, type: "coder", task: "t-c", agent: null },
      { ...coderRow, type: "reviewer", task: "t-d", agent: launch("anthropic/claude-sonnet-5-5") },
      { ...coderRow, type: "coder", task: null, agent: launch("anthropic/claude-sonnet-5-5") },
    ]
    expect(taskModels(rows)).toEqual({ "t-a": "claude-opus-5-5", "t-b": "z" })
  })
})
