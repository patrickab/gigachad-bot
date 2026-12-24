// Tests of the shared factory reads: which readers cause a core call, and what a reader sees of an answer or a failure.
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const api = vi.hoisted(() => ({ callFactory: vi.fn<(action: string, params: Record<string, unknown>) => Promise<unknown>>() }))
const changes = vi.hoisted(() => ({ listeners: new Set<() => unknown>() }))

vi.mock("@/lib/client/api", () => api)
// Like the real stream: a listener's next run waits for the promise its last one returned, here without a rest
vi.mock("@/lib/client/streams/factoryChanges", async () => {
  const { pacedRuns } = await import("@/lib/client/streams/pacedRuns")
  return {
    observeFactoryChanges: (listener: () => unknown) => {
      const runs = pacedRuns(listener, () => 0)
      changes.listeners.add(runs.ask)
      return () => {
        runs.stop()
        changes.listeners.delete(runs.ask)
      }
    },
  }
})

import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { CAPTURED_TASKS_LIST } from "@/lib/domain/__tests__/tasksListCaptured"

const PARAMS = { repo: "/git/repo" }
const listOf = (id: string) => ({ tasks: [{ ...CAPTURED_TASKS_LIST.tasks[0], id }] })
const settle = () => act(async () => { await vi.advanceTimersByTimeAsync(0) })

/** A factory change notice, or a reopened notice socket. */
async function notify() {
  act(() => changes.listeners.forEach((listener) => { void listener() }))
  await settle()
}

/** Hide or show the whole page. */
async function setPageVisibility(state: DocumentVisibilityState) {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(state)
  act(() => { document.dispatchEvent(new Event("visibilitychange")) })
  await settle()
}

interface ReaderOptions { isShown?: boolean; restMs?: number }

/** A mounted reader of the repo's tasks; its params are a new object on each render. */
async function mountReader(options: ReaderOptions = {}) {
  const reader = renderHook((props: ReaderOptions) => useFactoryRead("tasks.list", { ...PARAMS }, props), { initialProps: options })
  await settle()
  return reader
}

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  api.callFactory.mockReset().mockResolvedValue(listOf("task0001"))
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.useRealTimers()
})

describe("useFactoryRead", () => {
  it("reads once per notice for two visible readers, who share the answer", async () => {
    const first = await mountReader()
    const second = await mountReader()
    expect(api.callFactory).toHaveBeenCalledTimes(1)
    expect(api.callFactory).toHaveBeenCalledWith("tasks.list", PARAMS)

    api.callFactory.mockResolvedValue(listOf("task0002"))
    await notify()
    expect(api.callFactory).toHaveBeenCalledTimes(2)
    expect(first.result.current.answer?.tasks[0].id).toBe("task0002")
    expect(second.result.current.answer).toBe(first.result.current.answer)
  })

  it("never reads twice at a time: notices during a read cost one more after it", async () => {
    await mountReader()
    let finishRead = (_answer: unknown) => {}
    api.callFactory.mockReturnValueOnce(new Promise((resolve) => { finishRead = resolve }))
    await notify()
    await notify()
    await notify()
    expect(api.callFactory).toHaveBeenCalledTimes(2)

    finishRead(listOf("task0001"))
    await settle()
    expect(api.callFactory).toHaveBeenCalledTimes(3)
  })

  it("reads one action on a notice while the read of another is still pending", async () => {
    let isBrainstormSlow = false
    api.callFactory.mockImplementation(async (action) => {
      if (action === "tasks.list") return listOf("task0001")
      return isBrainstormSlow ? new Promise(() => {}) : ANSWER_SAMPLES["brainstorm.get"]
    })
    renderHook(() => useFactoryRead("brainstorm.get", PARAMS))
    const { rerender } = await mountReader({ isShown: true })
    const taskReads = () => api.callFactory.mock.calls.filter(([action]) => action === "tasks.list").length

    isBrainstormSlow = true
    await notify()
    expect(taskReads()).toBe(2)
    await notify()
    expect(taskReads()).toBe(3)

    rerender({ isShown: false })
    await notify()
    rerender({ isShown: true })
    await settle()
    expect(taskReads()).toBe(4)
  })

  it("reads nothing for null params", async () => {
    const { result } = renderHook(() => useFactoryRead("tasks.list", null))
    await notify()
    expect(api.callFactory).not.toHaveBeenCalled()
    expect(result.current).toMatchObject({ answer: undefined, error: null })
  })

  it("reads a missed notice once when the page shows again, and nothing without one", async () => {
    const { result } = await mountReader()
    await setPageVisibility("hidden")
    await setPageVisibility("visible")
    expect(api.callFactory).toHaveBeenCalledTimes(1)
    expect(result.current.answer?.tasks).toHaveLength(1)

    await setPageVisibility("hidden")
    await notify()
    await notify()
    expect(api.callFactory).toHaveBeenCalledTimes(1)
    await setPageVisibility("visible")
    expect(api.callFactory).toHaveBeenCalledTimes(2)
  })

  it("reads a missed notice once when the view shows again, and nothing without one", async () => {
    const { rerender } = await mountReader({ isShown: true })
    rerender({ isShown: false })
    rerender({ isShown: true })
    await settle()
    expect(api.callFactory).toHaveBeenCalledTimes(1)

    rerender({ isShown: false })
    await notify()
    expect(api.callFactory).toHaveBeenCalledTimes(1)
    rerender({ isShown: true })
    await settle()
    expect(api.callFactory).toHaveBeenCalledTimes(2)
  })

  it("reads a missed notice once when its tab comes to the front, and nothing before", async () => {
    let isActive = false
    const wrapper = ({ children }: { children: ReactNode }) => (
      <TabContext.Provider value={{ isActive } as TabContextValue}>{children}</TabContext.Provider>
    )
    const { rerender } = renderHook(() => useFactoryRead("tasks.list", PARAMS), { wrapper })
    await notify()
    expect(api.callFactory).not.toHaveBeenCalled()

    isActive = true
    rerender()
    await settle()
    expect(api.callFactory).toHaveBeenCalledTimes(1)
  })

  it("keeps the last answer for a reader that mounts again, and reads for it", async () => {
    const { unmount } = await mountReader()
    unmount()
    api.callFactory.mockReturnValue(new Promise(() => {}))
    const { result } = await mountReader()
    expect(result.current.answer?.tasks[0].id).toBe("task0001")
    expect(api.callFactory).toHaveBeenCalledTimes(2)
  })

  it("settles a refresh asked during a read with a read begun after it", async () => {
    let finishFirst = (_answer: unknown) => {}
    api.callFactory.mockReturnValueOnce(new Promise((resolve) => { finishFirst = resolve }))
    const { result } = await mountReader()

    api.callFactory.mockResolvedValue(listOf("newer001"))
    const refreshed = result.current.refresh()
    expect(api.callFactory).toHaveBeenCalledTimes(1)
    await act(async () => {
      finishFirst(listOf("stale001"))
      await refreshed
    })
    expect(api.callFactory).toHaveBeenCalledTimes(2)
    expect(result.current.answer?.tasks[0].id).toBe("newer001")
  })

  it("keeps the last answer and sets the error when a read fails, until the next good one", async () => {
    const { result } = await mountReader()
    api.callFactory.mockRejectedValueOnce(new Error("Factory is down"))
    await act(() => result.current.refresh())
    expect(result.current.error).toBe("Factory is down")
    expect(result.current.answer?.tasks[0].id).toBe("task0001")

    await act(() => result.current.refresh())
    expect(result.current.error).toBeNull()
  })

  it.each([
    ["tasks.list", { tasks: [] }, "tasks"],
    ["waves.list", ANSWER_SAMPLES["waves.list"], "tree"],
    ["brainstorm.get", ANSWER_SAMPLES["brainstorm.get"], "graph"],
  ] as const)("keeps the last %s answer and sets the problem line when the parser rejects one", async (action, good, field) => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => {})
    api.callFactory.mockResolvedValue(good)
    const { result } = renderHook(() => useFactoryRead(action, PARAMS))
    await waitFor(() => expect(result.current.answer).toBe(good))

    api.callFactory.mockResolvedValue({ ...good, [field]: undefined })
    await act(() => result.current.refresh())
    expect(result.current.error).toBe(`${action}: ${field} is missing`)
    expect(result.current.answer).toBe(good)
    expect(consoleError).toHaveBeenCalled()
  })

  it("reads a notice within restMs at its end", async () => {
    const restMs = 10_000
    await mountReader({ restMs })
    await notify()
    expect(api.callFactory).toHaveBeenCalledTimes(2)

    await notify()
    await act(async () => { await vi.advanceTimersByTimeAsync(restMs - 1_000) })
    expect(api.callFactory).toHaveBeenCalledTimes(2)
    await act(async () => { await vi.advanceTimersByTimeAsync(1_000) })
    expect(api.callFactory).toHaveBeenCalledTimes(3)
  })
})
