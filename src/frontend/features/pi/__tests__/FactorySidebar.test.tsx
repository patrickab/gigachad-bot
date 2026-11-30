import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import type { Chain, ChainRef } from "@/lib/domain/chain"
import type { FactoryPlan } from "@/lib/domain/factory"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), ApiError }
})

vi.mock("@/lib/backend/api", () => api)
vi.mock("@/features/pi/piSocket", () => ({ observePiSocket: () => () => {} }))

import { FactorySidebar } from "../FactorySidebar"

const REF: ChainRef = { repo: "/git/repo", store: "repo/chain" }
const meta = (id: string, seq: number) => ({ id, seq, at: "2025-01-01", by: "me" })
const spec = (id: string, seq: number, title: string) =>
  ({ ...meta(id, seq), plan_name: "p1", title, today: [], requirements: ["r"], constraints: [], priority: 0 })
const CHAIN: Chain = {
  repo: REF.repo, store: REF.store,
  logs: {
    idea: { seq: 2, items: [{ ...meta("i2", 2), title: "Idea B", text: "", priority: 1 }, { ...meta("i1", 1), title: "Idea A", text: "", priority: 0 }] },
    point: {
      seq: 4,
      items: [
        { ...meta("pt1", 3), title: "Open point", text: "", idea: ["i1"], state: "open" },
        { ...meta("pt2", 4), title: "Closed point", text: "", idea: [], state: "closed" },
      ],
    },
    decision: { seq: 5, items: [{ ...meta("d1", 5), title: "Decision", text: "", closes_points: ["pt2"], priority: 0 }] },
    plan: {
      seq: 7,
      items: [
        { ...meta("p1", 6), plan_name: "p1", approved: "yes", priority: 1 },
        { ...meta("p2", 7), plan_name: "p2", approved: "no", priority: 0 },
      ],
    },
    specification: { seq: 9, items: [spec("s1", 8, "Spec one"), spec("s2", 9, "Spec two")] },
  },
}
const PLAN_1 = {
  store: "team/p1", at: "2025-01-02", goals: [], execution: null,
  waves: [{ id: "w1", tag: "p1/w1", title: "w", stage: "building", goals: [], cost: 1, tasks: [] }],
} as FactoryPlan

const store: Record<string, string> = {}

beforeEach(() => {
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => store[key] ?? null,
    setItem: (key: string, value: string) => { store[key] = value },
    removeItem: (key: string) => { delete store[key] },
  })
  api.callFactory.mockImplementation(async (action: string, params: { plan?: string }) => {
    if (action === "chain.get") return CHAIN
    if (action === "plans.get" && params.plan === "p1") return PLAN_1
    throw new api.ApiError("no plan", 404, "not_found")
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  for (const key of Object.keys(store)) delete store[key]
})

const groupButton = (label: string) => screen.getByRole("button", { name: new RegExp(`^${label} \\d`) })
const hasNewDot = (label: string) => within(groupButton(label)).queryByRole("img", { name: "new" }) !== null

describe("FactorySidebar", () => {
  it("shows the groups with counts and new dots, and marks an opened group seen", async () => {
    render(<FactorySidebar chainRef={REF} />)
    await waitFor(() => expect(groupButton("In factory")).toHaveTextContent("In factory1"))

    const groups = [["Ideas", 2], ["To discuss", 1], ["Decisions", 1], ["Plans", 2], ["In factory", 1]] as const
    const names = screen.getAllByRole("button").filter((button) => button.hasAttribute("aria-expanded")).map((button) => button.textContent)
    expect(names).toEqual(groups.map(([label, count]) => `${label}${count}`))
    for (const [label] of groups) expect(hasNewDot(label)).toBe(true)

    fireEvent.click(groupButton("Ideas"))
    await waitFor(() => expect(hasNewDot("Ideas")).toBe(false))
    expect(JSON.parse(store[`gigachad:chain-seen:${REF.store}`]!).logs.idea).toBe(2)
    expect(hasNewDot("To discuss")).toBe(true)

    fireEvent.click(groupButton("Plans"))
    fireEvent.click(screen.getByRole("button", { name: "p1" }))
    expect(screen.getByRole("button", { name: "Spec one" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Spec two" })).toBeInTheDocument()

    fireEvent.click(groupButton("In factory"))
    expect(screen.getAllByText("p1").length).toBeGreaterThan(1)
  })
})
