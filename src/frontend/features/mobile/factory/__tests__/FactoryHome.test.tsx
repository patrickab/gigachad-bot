// The phone's factory page: the current tasks with their supervisors, and the older ones on request.
import { beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen } from "@testing-library/react"
import { factoryTask as task } from "@/features/factory/__tests__/factoryTask"

const REPO = "/git/repo"

const api = vi.hoisted(() => ({ callFactory: vi.fn(), readUnmergedThreads: async () => [] }))

vi.mock("@/lib/client/api", () => api)
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))
vi.mock("next/navigation", () => ({ useRouter: () => ({ back: () => {} }), usePathname: () => "/m/factory" }))
vi.mock("@/features/threads/sessionCheckouts", () => ({
  usePiRepositoriesRead: () => ({ repositories: [], isSettled: true }),
  piSessionRepository: () => null,
}))
vi.mock("@/features/threads/threadSessions", () => ({
  useSessionRows: () => ({
    rows: ["current", "older", "unrelated"].map((name) => ({ key: name, title: `${name} session`, thread: { threadId: name } })),
    loading: false,
  }),
  useSessionStatuses: () => new Map(),
  sessionStatusMark: () => null,
}))

import { FactoryHome } from "@/features/mobile/factory/FactoryHome"

const CURRENT_TASKS = [
  { ...task("wait0001", { repo: REPO, title: "Waiting task", state: "blocked" }), origin: "current" },
  task("work0001", { repo: REPO, title: "Working task", state: "running" }),
  task("done0001", { repo: REPO, title: "Recent task", state: "done", at: "2026-02-01T00:00:00Z" }),
]
const OLDER_TASK = { ...task("done0002", { repo: REPO, title: "Older task", state: "done", at: "2026-01-01T00:00:00Z" }), origin: "older" }

function taskListParams(): unknown[] {
  return api.callFactory.mock.calls.filter(([action]) => action === "tasks.list").map(([, params]) => params)
}

beforeEach(() => {
  api.callFactory.mockReset().mockImplementation(async (action: string, params: { all?: boolean }) => {
    if (action === "repos.list") return { repos: [REPO] }
    if (action === "waves.list") return { version: 1, waveRows: [] }
    if (action === "tasks.list") return { tasks: params.all ? [...CURRENT_TASKS, OLDER_TASK] : CURRENT_TASKS }
    throw new Error(`unexpected ${action}`)
  })
})

describe("FactoryHome", () => {
  it("lists the current tasks and their supervisors, and reads the history only on Show more", async () => {
    render(<FactoryHome />)

    await screen.findByText("Waiting task")
    expect(screen.getByText("Working task")).toBeTruthy()
    expect(screen.getByText("Recent task")).toBeTruthy()
    expect(screen.getByText("current session")).toBeTruthy()
    expect(screen.queryByText("older session")).toBeNull()
    expect(taskListParams()).toEqual([{ repo: REPO, rows: true }])

    fireEvent.click(screen.getByRole("button", { name: "Show more" }))

    await screen.findByText("Older task")
    expect(screen.getByText("older session")).toBeTruthy()
    expect(screen.queryByText("unrelated session")).toBeNull()
    expect(screen.queryByRole("button", { name: "Show more" })).toBeNull()
    expect(taskListParams()).toEqual([{ repo: REPO, rows: true }, { repo: REPO, all: true, rows: true }])
  })
})
