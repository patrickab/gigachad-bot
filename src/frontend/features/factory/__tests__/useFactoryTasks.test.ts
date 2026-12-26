// Tests of the shared task and wave lists of a repository with the factory calls stubbed: when they are read, and what stays after a failure.
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { FactoryTask, FactoryTaskStart, FactoryWave } from "@/lib/domain/factory"
import { factoryTask as task, factoryWave } from "./factoryTask"

const core = vi.hoisted(() => ({
  /** What the `waves.list` answer holds beside the listed waves. */
  answer: {} as Record<string, unknown>,
  /** A task no list holds: only `tasks.get` answers it. */
  unlisted: null as FactoryTask | null,
  listTasks: vi.fn<(repo: string) => Promise<FactoryTask[]>>(),
  listWaves: vi.fn<(repo: string) => Promise<FactoryWave[]>>(),
}))
const api = vi.hoisted(() => ({
  callFactory: vi.fn(async (action: string, params: Record<string, unknown> = {}) => {
    if (action === "waves.list") return { ...core.answer, waves: await core.listWaves(params.repo as string) }
    if (action === "tasks.get" && params.id === core.unlisted?.id) return core.unlisted
    if (action !== "tasks.list") throw new Error(`unexpected ${action}`)
    return { tasks: await core.listTasks(params.repo as string) }
  }),
}))
const changes = vi.hoisted(() => ({ listeners: new Set<() => void>() }))

vi.mock("@/lib/client/api", () => api)
vi.mock("@/lib/client/streams/factoryChanges", () => ({
  observeFactoryChanges: (listener: () => void) => {
    changes.listeners.add(listener)
    return () => changes.listeners.delete(listener)
  },
}))

import { launchTask, useFactoryLaunches, useFactoryTask, useFactoryTasks } from "@/features/factory/useFactoryTasks"
import { useFastLaneTasks } from "@/features/factory/panel/useFastLaneTasks"
import { FACTORY_VIEWS } from "@/lib/client"

/** A factory change notice, or a reopened notice socket: both run every listener. */
function notify() {
  for (const listener of changes.listeners) listener()
}

/** Each test reads its own repo: the task lists outlive a hook. */
let repo = ""
let count = 0

beforeEach(() => {
  core.answer = { version: 1 }
  count += 1
  repo = `/git/repo-${count}`
  core.listTasks.mockReset().mockResolvedValue([])
  core.listWaves.mockReset().mockResolvedValue([])
})

afterEach(() => {
  vi.useRealTimers()
})

describe("useFactoryTasks", () => {
  it("reads every task of the repo by path on mount, newest first", async () => {
    core.listTasks.mockResolvedValue([task("old00001"), task("cli00001", { createdAt: "2026-01-02T00:00:00Z" })])
    const { result } = renderHook(() => useFactoryTasks(repo))

    expect(result.current.tasks).toEqual([])
    await waitFor(() => expect(result.current.tasks.map((one) => one.id)).toEqual(["cli00001", "old00001"]))
    expect(api.callFactory).toHaveBeenCalledWith("tasks.list", { repo })
    expect(result.current.error).toBeNull()
  })

  it("reads the repo's waves next to its tasks, and again with them", async () => {
    core.listWaves.mockResolvedValue([factoryWave("wave1")])
    const { result } = renderHook(() => useFactoryTasks(repo))

    await waitFor(() => expect(result.current.waves.map((wave) => wave.id)).toEqual(["wave1"]))
    expect(api.callFactory).toHaveBeenCalledWith("waves.list", { repo, parts: ["waves"] })

    core.listWaves.mockResolvedValue([factoryWave("wave1"), factoryWave("wave2")])
    await act(() => result.current.refresh())
    expect(result.current.waves.map((wave) => wave.id)).toEqual(["wave1", "wave2"])
    expect(core.listWaves).toHaveBeenCalledTimes(2)
  })

  it("keeps the last waves and shows the error when waves.list fails otherwise", async () => {
    core.listWaves.mockResolvedValue([factoryWave("wave1")])
    const { result } = renderHook(() => useFactoryTasks(repo))
    await waitFor(() => expect(result.current.waves).toHaveLength(1))

    core.listWaves.mockRejectedValueOnce(new Error("Factory is down"))
    await act(() => result.current.refresh())
    expect(result.current.error).toBe("Factory is down")
    expect(result.current.waves.map((wave) => wave.id)).toEqual(["wave1"])
  })

  it("holds a new wave's running task back until the wave list has the wave, but not a task of a wave no longer listed", async () => {
    const ended = task("ended001", { wave: "long-ended", state: "done", running: false })
    const started = task("started1", { wave: "wave1" })
    core.listTasks.mockResolvedValue([ended])
    const { result } = renderHook(() => useFactoryTasks(repo))
    await waitFor(() => expect(result.current.tasks).toEqual([ended]))

    let finishWaves: (waves: FactoryWave[]) => void = () => {}
    core.listTasks.mockResolvedValue([ended, started])
    core.listWaves.mockReturnValueOnce(new Promise((resolve) => { finishWaves = resolve }))
    let refreshed: Promise<void> = Promise.resolve()
    await act(async () => { refreshed = result.current.refresh() })
    expect(result.current.tasks).toEqual([ended])

    await act(async () => {
      finishWaves([factoryWave("wave1")])
      await refreshed
    })
    expect(result.current.tasks).toEqual([ended, started])
  })

  it("shows a new wave's running task when the wave list cannot be read", async () => {
    const { result } = renderHook(() => useFactoryTasks(repo))
    await waitFor(() => expect(core.listWaves).toHaveBeenCalledTimes(1))

    core.listTasks.mockResolvedValue([task("started1", { wave: "wave1" })])
    core.listWaves.mockRejectedValueOnce(new Error("Factory is down"))
    await act(() => result.current.refresh())
    expect(result.current.tasks.map((one) => one.id)).toEqual(["started1"])
  })

  it("reads again on each factory change notice, observing the notices while mounted", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    const { unmount } = renderHook(() => useFactoryTasks(repo))
    await waitFor(() => expect(core.listTasks).toHaveBeenCalledTimes(1))
    expect(changes.listeners.size).toBeGreaterThan(0)

    act(() => notify())
    await waitFor(() => expect(core.listTasks).toHaveBeenCalledTimes(2))

    act(() => notify())
    await act(async () => { await vi.advanceTimersByTimeAsync(FACTORY_VIEWS.board.tasks(repo).restMs) })
    await waitFor(() => expect(core.listTasks).toHaveBeenCalledTimes(3))

    unmount()
    expect(changes.listeners.size).toBe(0)
  })

  it("does not poll", async () => {
    vi.useFakeTimers()
    renderHook(() => useFactoryTasks(repo))
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    expect(core.listTasks).toHaveBeenCalledTimes(1)

    await act(async () => { await vi.advanceTimersByTimeAsync(10 * 60_000) })
    expect(core.listTasks).toHaveBeenCalledTimes(1)
  })

  it("keeps the last waves and shows the parser's line when waves.list answers a shape it rejects", async () => {
    core.listWaves.mockResolvedValue([factoryWave("wave1")])
    const { result } = renderHook(() => useFactoryTasks(repo))
    await waitFor(() => expect(result.current.waves).toHaveLength(1))

    const errors = vi.spyOn(console, "error").mockImplementation(() => {})
    core.listWaves.mockResolvedValue([{ ...factoryWave("wave1"), tasks: undefined } as unknown as FactoryWave])
    await act(() => result.current.refresh())
    errors.mockRestore()
    expect(result.current.error).toBe("waves.list: waves[0].tasks is missing")
    expect(result.current.waves.map((wave) => wave.id)).toEqual(["wave1"])
  })

  it("answers a refresh asked during a read with a read started after it", async () => {
    let finishFirst: (tasks: FactoryTask[]) => void = () => {}
    core.listTasks.mockReturnValueOnce(new Promise((resolve) => { finishFirst = resolve }))
    const { result } = renderHook(() => useFactoryTasks(repo))
    expect(core.listTasks).toHaveBeenCalledTimes(1)

    core.listTasks.mockResolvedValue([task("task0003")])
    let refreshed: Promise<void> = Promise.resolve()
    act(() => { refreshed = Promise.all([result.current.refresh(), result.current.refresh()]).then(() => {}) })
    expect(core.listTasks).toHaveBeenCalledTimes(1)

    await act(async () => {
      finishFirst([task("stale001")])
      await refreshed
    })
    expect(core.listTasks).toHaveBeenCalledTimes(2)
    expect(result.current.tasks).toEqual([task("task0003")])
  })

  it("keeps the last tasks when a read fails, and clears the error with the next one", async () => {
    core.listTasks.mockResolvedValue([task("task0004")])
    const { result } = renderHook(() => useFactoryTasks(repo))
    await waitFor(() => expect(result.current.tasks).toHaveLength(1))

    core.listTasks.mockRejectedValueOnce(new Error("Unknown repo"))
    await act(() => result.current.refresh())
    expect(result.current.error).toBe("Unknown repo")
    expect(result.current.tasks).toEqual([task("task0004")])

    await act(() => result.current.refresh())
    expect(result.current.error).toBeNull()
  })
})

describe("a board beside an open fast-lane list", () => {
  it("reads each list once per notice, and nothing while the page is hidden", async () => {
    renderHook(() => useFactoryTasks(repo))
    renderHook(() => useFastLaneTasks(repo))
    await waitFor(() => expect(core.listWaves).toHaveBeenCalledTimes(1))
    expect(core.listTasks).toHaveBeenCalledTimes(1)
    await act(async () => {})

    await act(async () => notify())
    expect(core.listTasks).toHaveBeenCalledTimes(2)
    expect(core.listWaves).toHaveBeenCalledTimes(2)

    const visibility = vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden")
    act(() => { document.dispatchEvent(new Event("visibilitychange")) })
    await act(async () => notify())
    visibility.mockRestore()
    expect(core.listTasks).toHaveBeenCalledTimes(2)
    expect(core.listWaves).toHaveBeenCalledTimes(2)
  })
})

describe("launchTask", () => {
  it("keeps the launch until its task is in the list", async () => {
    const { result } = renderHook(() => ({ launches: useFactoryLaunches(repo), tasks: useFactoryTasks(repo).tasks }))
    await waitFor(() => expect(core.listWaves).toHaveBeenCalledTimes(1))
    await act(async () => {})

    let finishRead: (tasks: FactoryTask[]) => void = () => {}
    core.listTasks.mockReturnValueOnce(new Promise((resolve) => { finishRead = resolve }))
    api.callFactory.mockResolvedValueOnce({ tasks: [] })
    let launched: Promise<void> = Promise.resolve()
    await act(async () => { launched = launchTask({ repo, request: "Do it" } as FactoryTaskStart) })
    expect(result.current.launches).toHaveLength(1)

    await act(async () => {
      finishRead([task("launched")])
      await launched
    })
    expect(result.current.tasks.map((one) => one.id)).toEqual(["launched"])
    expect(result.current.launches).toEqual([])
  })
})

describe("useFactoryTask", () => {
  it("answers a task its repo's list leaves out as the core has it", async () => {
    core.unlisted = task("older001", { state: "done", running: false })
    renderHook(() => useFactoryTasks(repo))
    const one = renderHook(() => useFactoryTask("older001"))
    await waitFor(() => expect(one.result.current).toEqual(core.unlisted))
  })


  it("follows the task as the list of its repo has it", async () => {
    core.listTasks.mockResolvedValue([task("task0005")])
    const list = renderHook(() => useFactoryTasks(repo))
    const one = renderHook(() => useFactoryTask("task0005"))
    expect(renderHook(() => useFactoryTask("unknown0")).result.current).toBeUndefined()
    await waitFor(() => expect(one.result.current).toEqual(task("task0005")))

    core.listTasks.mockResolvedValue([task("task0005", { state: "done", round: 2, running: false })])
    await act(() => list.result.current.refresh())
    expect(one.result.current?.state).toBe("done")

    core.listTasks.mockResolvedValue([])
    await act(() => list.result.current.refresh())
    expect(one.result.current).toBeUndefined()
  })
})
