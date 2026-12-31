// The machines window over a stubbed backend: what it shows of each machine and what it saves.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"

const api = vi.hoisted(() => ({ fetchHosts: vi.fn(), fetchMachines: vi.fn(), fetchMachineStatuses: vi.fn(), saveMachines: vi.fn() }))
vi.mock("@/lib/client", () => api)

import { OWN_WHEEL_ATTRIBUTE } from "@/lib/wheelGestures"
import { MachinesWindow } from "../MachinesWindow"
import { placeMachines, type NetworkMachine } from "../NetworkMap"

const HERE = { name: "desk", ssh: null, address: "desk.ts.net", role: "host", tasks: ["ci", "cpu", "gpu"], preference: "normal" }
const CUBE = { name: "cube", ssh: "me@cube", address: null, role: "host", tasks: ["ci", "gpu"], preference: "normal" }
const STATUS = { problem: null, cores: 6, reserved_cores: 1, free_cores: 5, memory_total_mb: 131072, memory_free_mb: 65536, reservations: 1 }

/** The settings of a machine show once its card is pressed. */
const select = async (name: RegExp) => fireEvent.click(await screen.findByRole("button", { name }))

beforeEach(() => {
  api.fetchHosts.mockResolvedValue([])
  api.fetchMachines.mockResolvedValue([HERE, CUBE])
  api.fetchMachineStatuses.mockResolvedValue([
    { ...STATUS, id: "desk.ts.net", gpus: [], problem: "needs tmux" },
    { ...STATUS, id: "me@cube", gpus: [{ index: 0, name: "GTX 1080 Ti", memory_total_mb: 11264, memory_free_mb: 11264, busy_share: 0, reserved: true }] },
  ])
  api.saveMachines.mockImplementation(async (machines: unknown) => machines)
})

afterEach(() => vi.clearAllMocks())

describe("MachinesWindow", () => {
  it("shows what each machine has free or why it takes no work", async () => {
    render(<MachinesWindow onClose={() => {}} />)
    expect(await screen.findByText("needs tmux")).toBeTruthy()
    for (const text of ["1 reserved", "5/6 free", "64 GB free", "0/1 free"]) expect(screen.getAllByText(text).length).toBeGreaterThan(0)
  })

  it("lists a tailnet host of the same name by its address, unused until it gets a task", async () => {
    const peer = { ...HERE, ssh: "desk-1.ts.net", address: "desk-1.ts.net", tasks: [] }
    api.fetchMachines.mockResolvedValue([HERE, peer])
    api.fetchHosts.mockResolvedValue([{ name: "desk", address: "desk-1.ts.net", is_current: false, origin: null }])
    render(<MachinesWindow onClose={() => {}} />)
    expect(await screen.findByText("desk-1.ts.net")).toBeTruthy()
    await screen.findByText("gigachad does not answer")
    expect(screen.getAllByText("(current)")).toHaveLength(1)
    expect(screen.getByText("gigachad does not answer")).toBeTruthy()
    await select(/^desk desk-1/)
    fireEvent.click(screen.getByRole("button", { name: "GPU" }))
    await waitFor(() => expect(api.saveMachines).toHaveBeenCalledWith([HERE, { ...peer, tasks: ["gpu"] }]))
    await waitFor(() => expect(api.fetchMachineStatuses).toHaveBeenCalledTimes(2))
  })

  it("drops tests from a machine that becomes a workhorse", async () => {
    render(<MachinesWindow onClose={() => {}} />)
    await select(/^cube/)
    fireEvent.click(screen.getByRole("button", { name: "Role of cube" }))
    fireEvent.click(screen.getByRole("option", { name: "Workhorse" }))
    await waitFor(() => expect(api.saveMachines).toHaveBeenCalledWith([HERE, { ...CUBE, role: "workhorse", tasks: ["gpu"] }]))
  })

  it("adds a workhorse, and takes a refused one back with the reason", async () => {
    render(<MachinesWindow onClose={() => {}} />)
    await screen.findByText("cube")
    api.saveMachines.mockRejectedValueOnce(new Error("This machine is already in the list"))
    fireEvent.change(screen.getByLabelText("SSH address"), { target: { value: "me@lab" } })
    fireEvent.click(screen.getByRole("button", { name: "Add machine" }))
    expect(await screen.findByText("This machine is already in the list")).toBeTruthy()
    expect(screen.queryByRole("button", { name: /^me@lab/ })).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Add machine" }))
    await select(/^me@lab/)
    expect(screen.getByRole("button", { name: "Remove me@lab" })).toBeTruthy()
  })

  it("moves the map of the machines with two fingers and zooms it with a pinch", async () => {
    const { container } = render(<MachinesWindow onClose={() => {}} />)
    await screen.findByRole("button", { name: /^cube/ })
    const map = screen.getByRole("group", { name: "Network" })
    await waitFor(() => expect(map.hasAttribute(OWN_WHEEL_ATTRIBUTE)).toBe(true))
    const camera = () => /translate\((.+)px, ?(.+)px\) scale\((.+)\)/.exec((container.ownerDocument.querySelector(".react-flow__viewport") as HTMLElement).style.transform)!.slice(1).map(Number)
    const [x, y, zoom] = camera()
    fireEvent.wheel(map, { deltaX: 10, deltaY: 5 })
    await waitFor(() => expect(camera()).toEqual([x - 10, y - 5, zoom]))
    fireEvent.wheel(map, { deltaY: 10, ctrlKey: true })
    await waitFor(() => expect(camera()[2]).toBeLessThan(zoom))
  })

  it("places workhorses left and other hosts right of this host", () => {
    const machine = (id: string, role: NetworkMachine["role"], isCurrent = false): NetworkMachine =>
      ({ id, name: id, address: null, role, isCurrent, state: "", tone: "idle", status: undefined })
    const places = placeMachines([machine("here", "host", true), machine("cube", "workhorse"), machine("laptop", "host")])
    const x = (id: string) => places.get(id)?.x ?? NaN
    expect(x("cube")).toBeLessThan(x("here"))
    expect(x("here")).toBeLessThan(x("laptop"))
  })
})
