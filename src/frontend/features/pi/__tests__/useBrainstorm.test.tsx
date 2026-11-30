import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, render, waitFor } from "@testing-library/react"
import type { Brainstorm, BrainstormIdea, BrainstormRef } from "@/lib/domain/brainstorm"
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

import { useBrainstorm, type BrainstormData } from "../useBrainstorm"

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }
const meta = (id: string, seq: number) => ({ id, seq, at: "2025-01-01", by: "me" })
const IDEAS: BrainstormIdea[] = [
  { ...meta("idea-2", 2), title: "B", text: "", priority: 1 },
  { ...meta("idea-1", 1), title: "A", text: "", priority: 0 },
]
const BRAINSTORM: Brainstorm = {
  repo: REF.repo, store: REF.store,
  logs: {
    idea: { seq: 2, items: IDEAS },
    question: { seq: 0, items: [] },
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
  tree: { plans: [], ideas: [], questions: [], decisions: [] },
}
const PLAN_1 = { store: "repo/p1", at: "2025-01-02", goals: [], waves: [], execution: null } as FactoryPlan
const FLUSH = { store: "repo/p1", plan_name: "p1", at: "2025-01-03", goals: ["g1"], changed: true }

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
    if (action === "brainstorm.get") return BRAINSTORM
    if (action === "plans.get") {
      if (params.plan === "repo/p1") return PLAN_1
      throw new api.ApiError("no plan", 404, "not_found")
    }
    if (action === "brainstorm.flush") return FLUSH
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

function renderBrainstorm(): { current: BrainstormData | null } {
  const latest: { current: BrainstormData | null } = { current: null }
  function Probe() {
    latest.current = useBrainstorm(REF)
    return null
  }
  render(<Probe />)
  return latest
}

async function loadedBrainstorm() {
  const result = renderBrainstorm()
  await waitFor(() => expect(result.current?.groups).not.toBeNull())
  return result
}

const calls = (action: string) => api.callFactory.mock.calls.filter(([name]) => name === action)

describe("useBrainstorm", () => {
  it("reads the brainstorm and lists only the plans the factory has", async () => {
    const result = await loadedBrainstorm()
    expect(result.current?.brainstorm).toEqual(BRAINSTORM)
    expect(result.current?.groups?.factory.items).toEqual([{ plan: BRAINSTORM.logs.plan.items[0], factory: PLAN_1 }])
    expect(calls("plans.get").map(([, params]) => params)).toEqual([{ plan: "repo/p1" }, { plan: "repo/p2" }])
    expect(errors).not.toHaveBeenCalled()
  })

  it("sends mutations with the contract's params and re-reads after each", async () => {
    const result = await loadedBrainstorm()
    const brainstorm = result.current!
    const plan = BRAINSTORM.logs.plan.items[0]
    await act(() => brainstorm.add("idea", { title: "N", text: "", priority: 2 }))
    await act(() => brainstorm.edit("idea", IDEAS[0], { title: "C" }, "  clearer  "))
    await act(() => brainstorm.edit("idea", IDEAS[0], { title: "E" }, "   "))
    await act(() => brainstorm.move("idea", IDEAS, 1, 0))
    await act(() => brainstorm.purge("idea", "idea-1"))
    await act(async () => { expect(await brainstorm.flush(plan)).toEqual(FLUSH) })
    expect(calls("brainstorm.call").map(([, params]) => params)).toEqual([
      { repo: REF.repo, record: "idea", op: "add", data: { title: "N", text: "", priority: 2 } },
      { repo: REF.repo, record: "idea", op: "edit", id: "idea-2", based_on_seq: 2, data: { title: "C" }, reason: "clearer" },
      { repo: REF.repo, record: "idea", op: "edit", id: "idea-2", based_on_seq: 2, data: { title: "E" } },
      { repo: REF.repo, record: "idea", op: "edit", id: "idea-1", based_on_seq: 1, data: { priority: 2 } },
      { repo: REF.repo, record: "idea", op: "purge", id: "idea-1" },
    ])
    expect(calls("brainstorm.flush")).toEqual([["brainstorm.flush", { repo: REF.repo, plan_name: "p1" }]])
    expect(calls("brainstorm.get")).toHaveLength(7)

    const refused = new api.ApiError("changed meanwhile: diff", 409, "refused")
    api.callFactory.mockImplementationOnce(async () => { throw refused })
    const outcome = brainstorm.edit("idea", IDEAS[0], { title: "D" }).catch((cause: unknown) => ({ cause, reads: calls("brainstorm.get").length }))
    await act(async () => { expect(await outcome).toEqual({ cause: refused, reads: 8 }) })
  })

  it("keeps seen markers per store and re-reads on notices of the brainstorm store only", async () => {
    const result = await loadedBrainstorm()
    expect(result.current?.groups?.ideas.hasNew).toBe(true)
    act(() => result.current!.markSeen("ideas"))
    expect(result.current?.groups?.ideas.hasNew).toBe(false)
    expect(JSON.parse(store["gigachad:brainstorm-seen:repo/brainstorm"]).logs.idea).toBe(2)

    cleanup()
    socket.observers.length = 0
    api.callFactory.mockClear()
    const remounted = await loadedBrainstorm()
    expect(remounted.current?.groups?.ideas.hasNew).toBe(false)

    const [observer] = socket.observers
    act(() => observer.onHostEvent({ type: "sessions_changed", sessionPaths: ["/home/me/.pi/memory_store/repo/brainstorm/run/idea.jsonl"] }))
    await waitFor(() => expect(calls("brainstorm.get")).toHaveLength(2))
    act(() => observer.onHostEvent({ type: "sessions_changed", sessionPaths: ["/home/me/.pi/agent/sessions/s.jsonl"] }))
    await act(async () => {})
    expect(calls("brainstorm.get")).toHaveLength(2)
  })
})
