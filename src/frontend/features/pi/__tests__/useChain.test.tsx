import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, render, waitFor } from "@testing-library/react"
import type { Chain, ChainIdea, ChainRef } from "@/lib/domain/chain"
import type { FactoryPlan } from "@/lib/domain/factory"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), ApiError }
})
const socket = vi.hoisted(() => ({ observers: [] as { onHostEvent: (event: { type: string; sessionPaths?: unknown }) => void }[] }))

vi.mock("@/lib/backend/api", () => api)
vi.mock("@/features/pi/piSocket", () => ({
  observePiSocket: (observer: (typeof socket.observers)[number]) => {
    socket.observers.push(observer)
    return () => {}
  },
}))

import { useChain, type ChainData } from "../useChain"

const REF: ChainRef = { repo: "/git/repo", store: "repo/chain" }
const meta = (id: string, seq: number) => ({ id, seq, at: "2025-01-01", by: "me" })
const IDEAS: ChainIdea[] = [
  { ...meta("idea-2", 2), title: "B", text: "", priority: 1 },
  { ...meta("idea-1", 1), title: "A", text: "", priority: 0 },
]
const CHAIN: Chain = {
  repo: REF.repo, store: REF.store,
  logs: {
    idea: { seq: 2, items: IDEAS },
    point: { seq: 0, items: [] },
    decision: { seq: 0, items: [] },
    plan: {
      seq: 4,
      items: [
        { ...meta("plan-1", 3), plan_name: "p1", approved: "yes", priority: 1 },
        { ...meta("plan-2", 4), plan_name: "p2", approved: "no", priority: 0 },
      ],
    },
    specification: { seq: 0, items: [] },
  },
}
const PLAN_1 = { store: "team/p1", at: "2025-01-02", goals: [], waves: [], execution: null } as FactoryPlan

const store: Record<string, string> = {}
const errors = vi.spyOn(console, "error")

beforeEach(() => {
  for (const key of Object.keys(store)) delete store[key]
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => store[key] ?? null,
    setItem: (key: string, value: string) => { store[key] = value },
    removeItem: (key: string) => { delete store[key] },
  })
  errors.mockImplementation(() => {})
  api.callFactory.mockImplementation(async (action: string, params: { plan?: string }) => {
    if (action === "chain.get") return CHAIN
    if (action === "plans.get") {
      if (params.plan === "p1") return PLAN_1
      throw new api.ApiError("no plan", 404, "not_found")
    }
    if (action === "chain.flush") return { plan: "p1", goals: 0 }
    return { item: {} }
  })
})

afterEach(() => {
  cleanup()
  api.callFactory.mockReset()
  errors.mockReset()
  socket.observers.length = 0
  vi.unstubAllGlobals()
})

function renderChain(): { current: ChainData | null } {
  const latest: { current: ChainData | null } = { current: null }
  function Probe() {
    latest.current = useChain(REF)
    return null
  }
  render(<Probe />)
  return latest
}

async function loadedChain() {
  const result = renderChain()
  await waitFor(() => expect(result.current?.groups).not.toBeNull())
  return result
}

const calls = (action: string) => api.callFactory.mock.calls.filter(([name]) => name === action)

describe("useChain", () => {
  it("reads the chain and lists only the plans the factory has", async () => {
    const result = await loadedChain()
    expect(result.current?.chain).toEqual(CHAIN)
    expect(result.current?.groups?.factory.items).toEqual([{ plan: CHAIN.logs.plan.items[0], factory: PLAN_1 }])
    expect(errors).not.toHaveBeenCalled()
  })

  it("sends mutations with the contract's params and re-reads after each", async () => {
    const result = await loadedChain()
    const chain = result.current!
    const plan = CHAIN.logs.plan.items[0]
    await act(() => chain.edit("idea", IDEAS[0], { title: "C" }))
    await act(() => chain.move("idea", IDEAS, 1, 0))
    await act(() => chain.purge("idea", "idea-1"))
    await act(async () => { expect(await chain.flush(plan)).toEqual({ plan: "p1", goals: 0 }) })
    expect(calls("chain.call").map(([, params]) => params)).toEqual([
      { repo: REF.repo, tool: "idea_edit", args: { id: "idea-2", based_on_seq: 2, title: "C" } },
      { repo: REF.repo, tool: "idea_edit", args: { id: "idea-1", based_on_seq: 1, priority: 2 } },
      { repo: REF.repo, tool: "idea_purge", args: { id: "idea-1" } },
    ])
    expect(calls("chain.flush")).toEqual([["chain.flush", { repo: REF.repo, plan_name: "p1" }]])
    expect(calls("chain.get")).toHaveLength(5)

    const refused = new api.ApiError("changed meanwhile: diff", 409, "refused")
    api.callFactory.mockImplementationOnce(async () => { throw refused })
    const outcome = chain.edit("idea", IDEAS[0], { title: "D" }).catch((cause: unknown) => ({ cause, reads: calls("chain.get").length }))
    await act(async () => { expect(await outcome).toEqual({ cause: refused, reads: 6 }) })
  })

  it("keeps seen markers per store and re-reads on notices of the chain store only", async () => {
    const result = await loadedChain()
    expect(result.current?.groups?.ideas.hasNew).toBe(true)
    act(() => result.current!.markSeen("ideas"))
    expect(result.current?.groups?.ideas.hasNew).toBe(false)
    expect(JSON.parse(store["gigachad:chain-seen:repo/chain"]).logs.idea).toBe(2)

    cleanup()
    socket.observers.length = 0
    api.callFactory.mockClear()
    const remounted = await loadedChain()
    expect(remounted.current?.groups?.ideas.hasNew).toBe(false)

    const [observer] = socket.observers
    act(() => observer.onHostEvent({ type: "sessions_changed", sessionPaths: ["/home/me/.pi/memory_store/repo/chain/run/idea.jsonl"] }))
    await waitFor(() => expect(calls("chain.get")).toHaveLength(2))
    act(() => observer.onHostEvent({ type: "sessions_changed", sessionPaths: ["/home/me/.pi/agent/sessions/s.jsonl"] }))
    await act(async () => {})
    expect(calls("chain.get")).toHaveLength(2)
  })
})
