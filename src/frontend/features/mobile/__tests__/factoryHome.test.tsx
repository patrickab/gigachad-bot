// The phone's factory page with the factory calls stubbed: it reads the default task window, and the whole history only
// once the user asks for more finished tasks than the window holds.
import { fireEvent, render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { factoryTask } from "@/features/factory/__tests__/factoryTask"

const api = vi.hoisted(() => ({ callFactory: vi.fn() }))

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn(), back: vi.fn(), replace: vi.fn() }), usePathname: () => "/m/factory" }))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...(await importOriginal<object>()), ...api }))
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))
vi.mock("@/features/threads/sessionCheckouts", () => ({
  usePiRepositoriesRead: () => ({ repositories: [], isSettled: true }),
  piSessionRepository: () => undefined,
}))
vi.mock("@/features/threads/threadSessions", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useSessionRows: () => ({ rows: [], loading: false }),
}))

vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {}, removeItem: () => {} })
vi.stubGlobal("fetch", vi.fn(async () => new Response("{}", { headers: { "Content-Type": "application/json" } })))

import { FactoryHome } from "../factory/FactoryHome"

const recent = factoryTask("recent", { title: "Recent task", state: "done", running: false })
const older = factoryTask("older", { title: "Older task", state: "done", running: false })

it("reads the whole history only once more finished tasks are asked for, and shows them", async () => {
  api.callFactory.mockImplementation(async (action: string, params: { all?: boolean }) => {
    if (action === "repos.list") return { repos: ["/git/repo"] }
    if (action === "waves.list") return { waveRows: [] }
    if (action === "tasks.list") return { tasks: params.all ? [recent, older] : [recent] }
    throw new Error(`unexpected ${action}`)
  })
  const wholeHistoryReads = () => api.callFactory.mock.calls.filter(([action, params]) => action === "tasks.list" && params.all)

  render(<FactoryHome />)
  await screen.findByText("Recent task")
  expect(screen.queryByText("Older task")).toBeNull()
  expect(wholeHistoryReads()).toEqual([])

  fireEvent.click(screen.getByRole("button", { name: "Show more" }))
  await screen.findByText("Older task")
  expect(wholeHistoryReads()).not.toEqual([])
  expect(screen.queryByRole("button", { name: "Show more" })).toBeNull()
})
