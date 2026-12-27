// Tests of the shared task and wave lists of a repository with the factory calls stubbed: when they are read, and what stays after a failure.
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { FactoryTask, FactoryTaskDetail, FactoryTaskStart, FactoryWave, FactoryWaveRow } from "@/lib/domain/factory"
import { factoryTask as task, factoryWave } from "./factoryTask"

const core = vi.hoisted(() => ({
  /** What the `waves.list` answer holds beside the listed waves. */
  answer: {} as Record<string, unknown>,
  /** Whether the factory knows `rows` and the fields of `waveRows` the board shows. */
  isOlder: false,
  getTask: vi.fn<(id: string) => Promise<Partial<FactoryTaskDetail>>>(),
  listTasks: vi.fn<(repo: string) => Promise<FactoryTask[]>>(),
  listWaves: vi.fn<(repo: string) => Promise<FactoryWave[]>>(),
}))
const api = vi.hoisted(() => ({
  callFactory: vi.fn(async (action: string, params: Record<string, unknown> = {}) => {
    if (action === "waves.list") {
      const waves = await core.listWaves(params.repo as string)
      const isWhole = (params.parts as string[]).includes("waves")
      return { ...core.answer, ...(isWhole ? { waves } : { waveRows: core.isOlder ? waves.map(olderRowOf) : waves }) }
    }
    if (action === "tasks.get") return core.getTask(params.id as string)
    if (action !== "tasks.list") throw new Error(`unexpected ${action}`)
    if (core.isOlder && params.rows) throw new Error("tasks.list: unknown field rows; valid fields: repo, tag, all")
    return { tasks: await core.listTasks(params.repo as string) }
  }),
}))
/** The row of `wave` as a factory before the board's rows answers it. */
const olderRowOf = ({ id, tag, repo, title, stage, reason, running, interrupted, attention, counts, tasks }: FactoryWave): FactoryWaveRow =>
  ({ id, tag, repo, title, stage, reason, running, interrupted, attention, counts, tasks })
const changes = vi.hoisted(() => ({ listeners: new Set<() => void>() }))

vi.mock("@/lib/client/api", () => api)
vi.mock("@/lib/client/streams/factoryChanges", () => ({
  observeFactoryChanges: (listener: () => void) => {
    changes.listeners.add(listener)
    return () => changes.listeners.delete(listener)
  },
}))

import { launchTask, RETRY_FAILED_DETAIL_MS, useFactoryLaunches, useFactoryTasks, useOpenedTask } from "@/features/factory/useFactoryTasks"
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
  core.isOlder = false
  core.getTask.mockReset().mockRejectedValue(new Error("factory: not found"))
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
    expect(api.callFactory).toHaveBeenCalledWith("tasks.list", { repo, rows: true })
    expect(result.current.error).toBeNull()
  })

  it("reads the repo's waves next to its tasks, and again with them", async () => {
    core.listWaves.mockResolvedValue([factoryWave("wave1")])
    const { result } = renderHook(() => useFactoryTasks(repo))

    await waitFor(() => expect(result.current.waves.map((wave) => wave.id)).toEqual(["wave1"]))
    expect(api.callFactory).toHaveBeenCalledWith("waves.list", { repo, parts: ["waveRows"] })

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
    expect(result.current.error).toBe("waves.list: waveRows[0].tasks is missing")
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

describe("useFactoryTasks with an older factory", () => {
  it("reads the tasks and waves whole when the factory refuses rows, and again whole after a notice", async () => {
    core.isOlder = true
    core.listTasks.mockResolvedValue([task("task0006")])
    core.listWaves.mockResolvedValue([factoryWave("wave1", { merge: { at: "2026-01-02T00:00:00Z", from: "a", to: "b" } })])
    const { result } = renderHook(() => useFactoryTasks(repo))

    await waitFor(() => expect(result.current.tasks.map((one) => one.id)).toEqual(["task0006"]))
    expect(result.current.waves).toMatchObject([{ id: "wave1", createdAt: "2026-01-01T00:00:00Z", endedAt: "2026-01-02T00:00:00Z" }])
    expect(result.current.error).toBeNull()

    api.callFactory.mockClear()
    await act(() => result.current.refresh())
    expect(api.callFactory.mock.calls.filter(([action]) => action === "tasks.list")).toEqual([["tasks.list", { repo }]])
    expect(result.current.tasks).toHaveLength(1)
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

describe("useOpenedTask", () => {
  /** The detail of `listed` as `tasks.get` answers it. */
  const detailOf = (listed: ReturnType<typeof task>, lastMessage: string) => ({ ...listed, lastMessage })

  it("reads the detail and last message in one tasks.get per revision, and none for a listed row", async () => {
    const running = task("task0007", { round: 1 })
    core.listTasks.mockResolvedValue([running, task("task0008")])
    const list = renderHook(() => useFactoryTasks(repo))
    await waitFor(() => expect(list.result.current.tasks).toHaveLength(2))
    expect(core.getTask).not.toHaveBeenCalled()

    core.getTask.mockResolvedValue(detailOf(running, "first words"))
    const one = renderHook(() => useOpenedTask("task0007"))
    expect(one.result.current.task).toEqual(running)
    await waitFor(() => expect(one.result.current.detail).toMatchObject({ branch: "factory/task0007", lastMessage: "first words" }))
    await act(() => list.result.current.refresh())
    expect(core.getTask.mock.calls).toEqual([["task0007"]])

    const done = task("task0007", { round: 2, state: "done", running: false })
    core.listTasks.mockResolvedValue([done])
    core.getTask.mockResolvedValue(detailOf(done, "last words"))
    await act(() => list.result.current.refresh())
    await waitFor(() => expect(one.result.current.detail?.lastMessage).toBe("last words"))
    expect(core.getTask).toHaveBeenCalledTimes(2)
  })

  it("reads once when the list arrives after the task was opened", async () => {
    const running = task("task0009")
    core.listTasks.mockResolvedValue([running])
    let answer: (detail: Partial<FactoryTaskDetail>) => void = () => {}
    core.getTask.mockReturnValue(new Promise((resolve) => { answer = resolve }))
    const { result } = renderHook(() => ({ list: useFactoryTasks(repo), one: useOpenedTask("task0009") }))
    await waitFor(() => expect(result.current.one.task).toEqual(running))

    await act(async () => answer(detailOf(running, "hello")))
    expect(result.current.one.detail?.lastMessage).toBe("hello")
    expect(core.getTask).toHaveBeenCalledTimes(1)
  })

  it("shows why a detail read failed beside the row, and clears it with the next good one", async () => {
    core.listTasks.mockResolvedValue([task("task0010")])
    const { result } = renderHook(() => ({ list: useFactoryTasks(repo), one: useOpenedTask("task0010") }))
    await waitFor(() => expect(result.current.list.isRead).toBe(true))
    await waitFor(() => expect(result.current.one).toMatchObject({ task: { id: "task0010" }, error: "factory: not found" }))

    const moved = task("task0010", { round: 2 })
    core.listTasks.mockResolvedValue([moved])
    core.getTask.mockResolvedValue(detailOf(moved, "back"))
    await act(() => result.current.list.refresh())
    await waitFor(() => expect(result.current.one).toMatchObject({ detail: { lastMessage: "back" }, error: null }))
  })

  it("reads a failed detail again after a while, though its row never moves", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    const done = task("task0011", { state: "done", running: false })
    core.listTasks.mockResolvedValue([done])
    const { result } = renderHook(() => ({ list: useFactoryTasks(repo), one: useOpenedTask("task0011") }))
    await waitFor(() => expect(result.current.one.error).toBe("factory: not found"))

    core.getTask.mockResolvedValue(detailOf(done, "back"))
    await act(async () => { await vi.advanceTimersByTimeAsync(RETRY_FAILED_DETAIL_MS) })
    await waitFor(() => expect(result.current.one).toMatchObject({ detail: { lastMessage: "back" }, error: null }))
  })

  it("answers a task its repo's list leaves out as the core has it", async () => {
    const older = detailOf(task("older001", { state: "done", running: false }), "done")
    core.getTask.mockResolvedValue(older)
    renderHook(() => useFactoryTasks(repo))
    const one = renderHook(() => useOpenedTask("older001"))
    await waitFor(() => expect(one.result.current.task).toEqual(older))
  })

  it("follows the task as the list of its repo has it", async () => {
    core.listTasks.mockResolvedValue([task("task0005")])
    const list = renderHook(() => useFactoryTasks(repo))
    const one = renderHook(() => useOpenedTask("task0005"))
    expect(renderHook(() => useOpenedTask("unknown0")).result.current.task).toBeUndefined()
    await waitFor(() => expect(one.result.current.task).toEqual(task("task0005")))

    core.listTasks.mockResolvedValue([task("task0005", { state: "done", round: 2, running: false })])
    await act(() => list.result.current.refresh())
    expect(one.result.current.task?.state).toBe("done")

    core.listTasks.mockResolvedValue([])
    await act(() => list.result.current.refresh())
    expect(one.result.current.task).toBeUndefined()
  })
})
