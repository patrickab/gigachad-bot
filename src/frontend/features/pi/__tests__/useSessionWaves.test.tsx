// Tests of `useSessionWaves`: the waves.list answer it exposes, the early display from `localStorage` and the bounds of
// that store, one read and one stored entry for several hooks, the brainstorm. The factory API and the
// change notices are stubbed; each call answers a new object, as a parsed response does.
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, render, waitFor } from "@testing-library/react"
import type { FactoryAgentRow, FactoryWaveListParts, FactoryWaveRow } from "@/lib/domain/factory"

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

import { MAX_STORED_ANSWER_CHARS, MAX_STORED_SESSIONS, useSessionWaves, type SessionFactory } from "../useSessionWaves"

afterEach(() => {
  cleanup()
  api.callFactory.mockReset()
  vi.unstubAllGlobals()
})

const STORE_KEY = "gigachad:session-waves:me"

const SAMPLE = ANSWER_SAMPLES["waves.list"]
const wave: FactoryWaveRow = {
  id: "w1", tag: "p/w1", repo: "/git/repo", title: "feat: w1", stage: "building", reason: null, running: true, interrupted: false, attention: false,
  counts: { done: 1, total: 2 }, tasks: [{ id: "t1", state: "done" }, { id: "t2", state: "running" }],
}
const activeAgent: FactoryAgentRow = { ...SAMPLE.agents.rows[0], active: true }

const LIST: FactoryWaveListParts = { waveRows: [wave], activeAgents: [activeAgent], cost: 1.25, brainstormRef: null }
/** What the hook shows of `LIST`. */
const SHOWN = { waves: [wave], activeAgents: [activeAgent], cost: 1.25, brainstorm: null }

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

describe("useSessionWaves", () => {
  it("asks only for the parts its readers show and answers them", async () => {
    api.callFactory.mockResolvedValue(LIST)
    const result = renderHook()
    await waitFor(() => expect(result.current?.isRead).toBe(true))
    expect(api.callFactory.mock.calls).toEqual([["waves.list", { origin: "me", parts: ["waveRows", "activeAgents", "cost", "brainstormRef"] }]])
    expect(result.current).toMatchObject(SHOWN)
  })

  it.each([
    ["a whole stored list", JSON.stringify(LIST), true],
    ["an array of waves of an older build", JSON.stringify([wave]), false],
    ["a full list of an older build", JSON.stringify(SAMPLE), false],
    ["broken JSON", "{", false],
    ["nothing", null, false],
  ])("shows %s until the first read answers", (_name, stored, isShown) => {
    stubStorage(stored)
    api.callFactory.mockImplementation(() => new Promise(() => {}))
    const result = renderHook()
    if (isShown) expect(result.current).toMatchObject(SHOWN)
    else expect(result.current).toMatchObject({ waves: [], activeAgents: [], cost: null, isRead: false })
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
    await waitFor(() => expect(hooks.map((hook) => hook.current?.waves)).toEqual([[wave], [wave], [wave]]))
    expect([readCount(), storedCount()]).toEqual([1, 1])

    const changed: FactoryWaveListParts = { ...LIST, waveRows: [{ ...wave, id: "w2" }] }
    api.callFactory.mockResolvedValue(changed)
    act(() => notices.listeners.forEach((listener) => { void listener() }))
    await waitFor(() => expect(hooks.map((hook) => hook.current?.waves[0].id)).toEqual(["w2", "w2", "w2"]))
    expect([readCount(), storedCount()]).toEqual([2, 2])
    expect(JSON.parse(entries[STORE_KEY]).waveRows[0].id).toBe("w2")
  })
})

describe("useSessionWaves store", () => {
  it("stores the answer of a session with many waves and shows it early on the next mount", async () => {
    const stored = stubWritableStorage()
    const tasks = Array.from({ length: 20 }, (_, index) => ({ id: `4ae7325b-1111-4222-8333-0000000000${index + 10}`, state: "done" as const }))
    const waveRows = Array.from({ length: 100 }, (_, index) => ({ ...wave, id: `w${index}`, title: "feat(factory): " + "a long title ".repeat(6), tasks }))
    api.callFactory.mockResolvedValue({ ...LIST, waveRows })
    renderHook()
    await waitFor(() => expect(stored[STORE_KEY]).toBeDefined())
    cleanup()
    api.callFactory.mockImplementation(() => new Promise(() => {}))
    expect(renderHook().current).toMatchObject({ ...SHOWN, waves: waveRows })
  })

  it("stores the cost of a session whose waves all ended long ago", async () => {
    const stored = stubWritableStorage()
    api.callFactory.mockResolvedValue({ ...LIST, waveRows: [], activeAgents: [] })
    renderHook()
    await waitFor(() => expect(stored[STORE_KEY]).toBeDefined())
  })

  it("removes the stored entry when the session has no factory work", async () => {
    const stored = stubWritableStorage({ [STORE_KEY]: JSON.stringify(LIST) })
    const empty: FactoryWaveListParts = { waveRows: [], activeAgents: [], cost: null, brainstormRef: null }
    api.callFactory.mockResolvedValue(empty)
    renderHook()
    await waitFor(() => expect(stored[STORE_KEY]).toBeUndefined())
  })

  it("keeps the answers of the newest sessions only, dropping older and leftover entries", async () => {
    const stored = stubWritableStorage({ "gigachad:session-waves:leftover": JSON.stringify(LIST), "gigachad:draft:pi:s0": "kept" })
    api.callFactory.mockResolvedValue(LIST)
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
    const huge: FactoryWaveListParts = { ...LIST, waveRows: [{ ...wave, title: "x".repeat(MAX_STORED_ANSWER_CHARS) }] }
    api.callFactory.mockResolvedValue(huge)
    const result = renderHook()
    await waitFor(() => expect(result.current?.waves).toEqual(huge.waveRows))
    expect(stored[STORE_KEY]).toBeUndefined()
  })
})

describe("useSessionWaves brainstorm", () => {
  const BRAINSTORM_REF = { repo: "/git/repo", store: "repo/brainstorm" }
  const BRAINSTORM_LIST: FactoryWaveListParts = { waveRows: [], activeAgents: [], cost: null, brainstormRef: BRAINSTORM_REF }

  it.each([
    ["with a brainstorm", BRAINSTORM_LIST, BRAINSTORM_REF],
    ["without a brainstorm", LIST, null],
  ])("exposes the brainstorm of an answer %s", async (_name, answer, brainstormRef) => {
    const stored = stubWritableStorage()
    api.callFactory.mockResolvedValue(answer)
    const result = renderHook()
    await waitFor(() => expect(result.current?.waves).toEqual(answer.waveRows))
    expect(result.current?.brainstorm).toEqual(brainstormRef)
    expect(JSON.parse(stored[STORE_KEY]).brainstormRef).toEqual(answer.brainstormRef)
  })
})

describe("useSessionWaves failed reads", () => {
  const answerWith = (waveList: unknown) => async () => {
    if (waveList instanceof Error) throw waveList
    return waveList
  }

  it.each([
    ["a failed call", new Error("502 upstream"), "waves.list failed: 502 upstream"],
    ["an answer of an unknown shape", { waves: [], brainstorm: { repo: "/r", store: "r/b" } }, "waves.list: brainstormRef is missing"],
  ])("reports %s and keeps the stored list", async (_name, answer, message) => {
    stubStorage(JSON.stringify(LIST))
    vi.spyOn(console, "error").mockImplementation(() => {})
    api.callFactory.mockImplementation(answerWith(answer))
    const result = renderHook()
    await waitFor(() => expect(result.current?.error).toContain(message))
    expect(result.current).toMatchObject(SHOWN)
  })

  it("reports an answer of a newer version as the parser's line and keeps the last good answer", async () => {
    stubWritableStorage()
    vi.spyOn(console, "error").mockImplementation(() => {})
    let waveList: unknown = LIST
    api.callFactory.mockImplementation(async () => waveList)
    const result = renderHook()
    await waitFor(() => expect(result.current?.waves).toEqual([wave]))

    waveList = { ...LIST, version: 2 }
    act(() => result.current?.refresh())
    await waitFor(() => expect(result.current?.error).toBe("waves.list: answer version 2, this frontend knows 1: the frontend is older than the factory"))
    expect(result.current).toMatchObject(SHOWN)
  })

  it("drops a stored answer the parser rejects and removes its entry", () => {
    const stored = stubWritableStorage({ [STORE_KEY]: JSON.stringify({ ...LIST, version: 2 }) })
    vi.spyOn(console, "error").mockImplementation(() => {})
    api.callFactory.mockImplementation(() => new Promise(() => {}))
    expect(renderHook().current).toMatchObject({ waves: [], isRead: false })
    expect(stored[STORE_KEY]).toBeUndefined()
  })
})
