// Tests of `useBrainstorm`: reads on mount and notices, none while not shown, how adds, edits and purges settle, and loading an ended plan.
// The factory API and the change notices are stubbed.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { narrowBrainstorm, type Brainstorm, type BrainstormRef } from "@/lib/domain/brainstorm"

const api = vi.hoisted(() => ({ callFactory: vi.fn() }))
const changes = vi.hoisted(() => ({ listeners: [] as (() => void)[] }))

vi.mock("@/lib/client/api", () => api)
vi.mock("@/lib/client/streams/factoryChanges", () => ({
  observeFactoryChanges: (listener: () => unknown) => {
    const notify = () => { void listener() }
    changes.listeners.push(notify)
    return () => { changes.listeners = changes.listeners.filter((other) => other !== notify) }
  },
}))

import { useBrainstorm } from "../useBrainstorm"

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }
// The published `brainstorm.get` sample, as the factory answers it, on this test's ref.
const BRAINSTORM: Brainstorm = { ...narrowBrainstorm(ANSWER_SAMPLES["brainstorm.get"]), ...REF }
const [IDEA] = BRAINSTORM.logs.idea.items
const brainstormReads = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.get")

afterEach(() => {
  cleanup()
  api.callFactory.mockReset()
  vi.restoreAllMocks()
})

describe("useBrainstorm", () => {
  it("re-reads on a factory notice, keeps the last answer when that read fails, and re-reads then rejects a failed edit", async () => {
    api.callFactory.mockResolvedValueOnce(BRAINSTORM).mockRejectedValueOnce(new Error("down"))
    const { result } = renderHook(() => useBrainstorm(REF, "session-1"))
    await waitFor(() => expect(result.current.brainstorm).toEqual(BRAINSTORM))

    act(() => changes.listeners[0]())
    await waitFor(() => expect(result.current.readError).toBe("down"))
    expect(brainstormReads()).toHaveLength(2)
    expect(brainstormReads()[1][1]).toEqual({ repo: REF.repo, slim: true })
    expect(result.current.brainstorm).toEqual(BRAINSTORM)

    const refusal = new Error("stale edit")
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.call") throw refusal
      return BRAINSTORM
    })
    await expect(act(() => result.current.edit("idea", IDEA, { title: "B" }, "  clearer "))).rejects.toBe(refusal)
    expect(api.callFactory).toHaveBeenCalledWith("brainstorm.call", {
      repo: REF.repo, record: "idea", op: "edit", id: IDEA.id, based_on_seq: IDEA.seq, data: { title: "B" }, reason: "clearer",
    }, { origin: "session-1" })
    expect(brainstormReads()).toHaveLength(3)
  })

  it.each([
    { reason: "  why ", sentReason: { reason: "why" } },
    { reason: "  ", sentReason: {} },
  ])("adds with reason $sentReason, re-reads after it settles and rejects with the call's error", async ({ reason, sentReason }) => {
    api.callFactory.mockResolvedValue(BRAINSTORM)
    const { result } = renderHook(() => useBrainstorm(REF, "session-1"))
    await waitFor(() => expect(result.current.brainstorm).toEqual(BRAINSTORM))
    const data = { title: "Yes", text: "", from: ["question-1", IDEA.id] }

    await act(() => result.current.add("decision", data, reason))
    expect(api.callFactory).toHaveBeenLastCalledWith("brainstorm.get", { repo: REF.repo, slim: true })
    expect(api.callFactory).toHaveBeenCalledWith("brainstorm.call", { repo: REF.repo, record: "decision", op: "add", data, ...sentReason }, { origin: "session-1" })

    const refusal = new Error("refused")
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.call") throw refusal
      return BRAINSTORM
    })
    const readsBefore = brainstormReads().length
    await expect(act(() => result.current.add("decision", data))).rejects.toBe(refusal)
    expect(brainstormReads()).toHaveLength(readsBefore + 1)
  })

  it("shows a slow read's answer and folds the notices that arrive meanwhile into one follow-up read", async () => {
    const slowReads: ((brainstorm: Brainstorm) => void)[] = []
    api.callFactory.mockImplementation(() => new Promise((resolve) => { slowReads.push(resolve) }))
    const { result } = renderHook(() => useBrainstorm(REF, "session-1"))
    act(() => {
      for (let index = 0; index < 3; index += 1) changes.listeners[0]()
    })
    expect(brainstormReads()).toHaveLength(1)

    await act(async () => slowReads[0](BRAINSTORM))
    expect(result.current.brainstorm).toEqual(BRAINSTORM)
    await waitFor(() => expect(brainstormReads()).toHaveLength(2))

    const changed = { ...BRAINSTORM, graph: { ...BRAINSTORM.graph, roots: [] } }
    await act(async () => slowReads[1](changed))
    expect(result.current.brainstorm).toEqual(changed)
    expect(brainstormReads()).toHaveLength(2)
  })

  it.each([
    ["without a graph", { ...BRAINSTORM, graph: undefined }, "brainstorm.get: graph is missing"],
    ["of a newer version", { ...BRAINSTORM, version: 2 }, "brainstorm.get: answer version 2, this frontend knows 1: the frontend is older than the factory"],
  ])("keeps the last brainstorm and shows the parser's line for an answer %s", async (_name, rejected, problem) => {
    vi.spyOn(console, "error").mockImplementation(() => {})
    api.callFactory.mockResolvedValueOnce(BRAINSTORM).mockResolvedValueOnce(rejected)
    const { result } = renderHook(() => useBrainstorm(REF, "session-1"))
    await waitFor(() => expect(result.current.brainstorm).toEqual(BRAINSTORM))

    act(() => changes.listeners[0]())
    await waitFor(() => expect(result.current.readError).toBe(problem))
    expect(result.current.brainstorm).toEqual(BRAINSTORM)
  })

  it("keeps a purged item hidden while reads still carry it, in its own repo only", async () => {
    api.callFactory.mockResolvedValue(BRAINSTORM)
    const { result, rerender } = renderHook(({ ref }) => useBrainstorm(ref, "session-1"), { initialProps: { ref: REF } })
    await waitFor(() => expect(result.current.brainstorm).toEqual(BRAINSTORM))
    await act(() => result.current.purge("idea", IDEA.id))
    await waitFor(() => expect(brainstormReads()).toHaveLength(2))
    await act(async () => changes.listeners[0]())
    expect(result.current.brainstorm?.logs.idea.items.map(({ id }) => id)).not.toContain(IDEA.id)
    expect(result.current.brainstorm?.logs.plan).toEqual(BRAINSTORM.logs.plan)

    rerender({ ref: { repo: "/git/other", store: "other/brainstorm" } })
    await waitFor(() => expect(result.current.brainstorm).toEqual(BRAINSTORM))
  })

  it("keeps a purged item hidden from the held answer a remounted view shows first", async () => {
    api.callFactory.mockResolvedValue(BRAINSTORM)
    const first = renderHook(() => useBrainstorm(REF, "session-1"))
    await waitFor(() => expect(first.result.current.brainstorm).toEqual(BRAINSTORM))
    api.callFactory.mockImplementation((action: string) => (action === "brainstorm.get" ? new Promise(() => {}) : Promise.resolve({})))
    await act(() => first.result.current.purge("idea", IDEA.id))
    first.unmount()

    const second = renderHook(() => useBrainstorm(REF, "session-1"))
    expect(second.result.current.brainstorm?.logs.plan).toEqual(BRAINSTORM.logs.plan)
    expect(second.result.current.brainstorm?.logs.idea.items.map(({ id }) => id)).not.toContain(IDEA.id)
  })

  it("shows a purged item again when the purge fails", async () => {
    api.callFactory.mockResolvedValue(BRAINSTORM)
    const { result } = renderHook(() => useBrainstorm(REF, "session-1"))
    await waitFor(() => expect(result.current.brainstorm).toEqual(BRAINSTORM))
    const refusal = new Error("refused")
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.call") throw refusal
      return BRAINSTORM
    })
    await expect(act(() => result.current.purge("idea", IDEA.id))).rejects.toBe(refusal)
    expect(result.current.brainstorm).toEqual(BRAINSTORM)
  })

  it("reads nothing while not shown, then once after missed notices, keeping the last answer meanwhile", async () => {
    api.callFactory.mockResolvedValue(BRAINSTORM)
    const { result, rerender } = renderHook(({ isShown }) => useBrainstorm(REF, "session-1", isShown), { initialProps: { isShown: false } })
    await act(async () => changes.listeners[0]())
    expect(brainstormReads()).toHaveLength(0)

    rerender({ isShown: true })
    await waitFor(() => expect(result.current.brainstorm).toEqual(BRAINSTORM))
    rerender({ isShown: false })
    await act(async () => {
      changes.listeners[0]()
      changes.listeners[0]()
    })
    expect(brainstormReads()).toHaveLength(1)

    const changed = { ...BRAINSTORM, graph: { ...BRAINSTORM.graph, roots: [] } }
    api.callFactory.mockResolvedValue(changed)
    rerender({ isShown: true })
    expect(result.current.brainstorm).toEqual(BRAINSTORM)
    await waitFor(() => expect(result.current.brainstorm).toEqual(changed))
    expect(brainstormReads()).toHaveLength(2)
  })

  it("brings an ended plan's part once for several callers, after a failed load that can be tried again", async () => {
    const DETAILS = ANSWER_SAMPLES["brainstorm.details"]
    const planLoads = () => api.callFactory.mock.calls.filter(([, params]) => params.plans !== undefined)
    let isPlanLoadFailing = true
    api.callFactory.mockImplementation(async (action: string, params: { plans?: string[] }) => {
      if (action === "brainstorm.get") return ANSWER_SAMPLES["brainstorm.get slim"]
      if (params.plans === undefined) return { ...DETAILS, plans: {} }
      if (isPlanLoadFailing) throw new Error("down")
      return { ...DETAILS, texts: {} }
    })
    const { result } = renderHook(() => useBrainstorm(REF, "session-1"))
    await waitFor(() => expect(result.current.brainstorm?.unloadedTextIds?.size).toBe(0))
    await expect(act(() => result.current.loadPlan("plan-1"))).rejects.toThrow("down")
    expect(result.current.brainstorm?.settledPlans).toHaveProperty("plan-1")
    expect(result.current.readError).toBeNull()

    isPlanLoadFailing = false
    const second = renderHook(() => useBrainstorm(REF, "session-2"))
    await act(() => Promise.all([result.current.loadPlan("plan-1"), second.result.current.loadPlan("plan-1")]))
    await act(() => result.current.loadPlan("plan-1"))
    expect(planLoads()).toHaveLength(2)
    const [point] = DETAILS.plans["plan-1"].part.points
    for (const view of [result, second.result]) {
      expect(view.current.brainstorm?.settledPlans).toEqual({})
      expect(view.current.brainstorm?.logs.point.items).toContainEqual(point)
    }

    await act(() => result.current.purge("point", point.id))
    expect(result.current.brainstorm?.logs.point.items).not.toContainEqual(point)
  })

  it("answers null for a null ref without reading", () => {
    const { result } = renderHook(() => useBrainstorm(null, null))
    expect(result.current.brainstorm).toBeNull()
    expect(api.callFactory).not.toHaveBeenCalled()
  })
})
