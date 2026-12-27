// A factory task opened by its address on the phone: its session is read once the task list arrived, never without an id,
// and a finished task opens on the core's last message.
import { render, screen, waitFor } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import type { FactoryTask } from "@/lib/domain/factory"
import { factoryTask } from "@/features/factory/__tests__/factoryTask"

const list = vi.hoisted(() => ({ arrived: Promise.withResolvers<void>(), tasks: [] as FactoryTask[] }))
const api = vi.hoisted(() => ({
  fetchLegacySessionItems: vi.fn(async (_sessionId: string) => ({ items: [], complete: true })),
  callFactory: vi.fn(async (action: string, params: { id?: string }) => {
    if (action === "tasks.list") { await list.arrived.promise; return { tasks: list.tasks } }
    if (action === "waves.list") return { waveRows: [] }
    if (action === "tasks.timeline") return { entries: [], next: 0 }
    if (action === "tasks.get") { await list.arrived.promise; return { ...list.tasks.find((task) => task.id === params.id), lastMessage: "All fixed" } }
    return {}
  }),
}))

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn(), back: vi.fn(), replace: vi.fn() }), usePathname: () => "/m/task" }))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...(await importOriginal<object>()), ...api }))
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))

vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {}, removeItem: () => {} })

import { TaskScreen } from "../factory/TaskScreen"

it("reads the task's session when the list arrives after the screen opened", async () => {
  list.tasks = [factoryTask("t1", { title: "Late task" })]
  render(<TaskScreen repo="/git/repo" taskId="t1" />)
  expect(api.fetchLegacySessionItems).not.toHaveBeenCalled()
  list.arrived.resolve()
  await screen.findByText("Late task")
  await waitFor(() => expect(api.fetchLegacySessionItems).toHaveBeenCalled())
  expect(new Set(api.fetchLegacySessionItems.mock.calls.map(([id]) => id))).toEqual(new Set(["s-t1"]))
  expect(screen.queryByText(/could not be read/)).toBeNull()
})

it("opens a finished task on the last message the core answers", async () => {
  list.tasks = [factoryTask("t2", { state: "done", running: false })]
  list.arrived.resolve()
  render(<TaskScreen repo="/git/other" taskId="t2" />)
  expect(await screen.findByText("All fixed")).toBeInTheDocument()
})
