// Tests of the Brainstorm tab's edits, each asserted through the `brainstorm.call` it sends: rename, texts with a reason, delete,
// park, approve and the architect toggle, and a refused edit.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import type { Brainstorm, BrainstormRef, GraphNode } from "@/lib/domain/brainstorm"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), ApiError }
})

vi.mock("@/lib/backend/api", () => api)
vi.mock("@/features/pi/piSocket", () => ({ observePiSocket: () => () => {} }))

import { FactoryBrainstorm } from "../FactorySidebar"

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }
const meta = (id: string, seq: number) => ({ id, seq, at: "2025-01-01", by: "me" })
const node = (kind: GraphNode["kind"], id: string, title: string, from: string[] = []): GraphNode =>
  ({ kind, id, title, state: null, cost: 0, tokens: { input: 0, output: 0 }, status: "decided", needsOwner: false, from, missing: [] })
const BRAINSTORM: Brainstorm = {
  repo: REF.repo, store: REF.store,
  logs: {
    idea: { seq: 5, items: [{ ...meta("i1", 5), title: "Old", text: "", priority: 0, parked: "no", from: [] }] },
    question: { seq: 0, items: [] },
    decision: { seq: 0, items: [] },
    plan: { seq: 6, items: [{ ...meta("p1", 6), plan_name: "p1", approved: "no", architect: "no", factory_plans: [], priority: 0, from: [] }] },
    specification: {
      seq: 8,
      items: [{ ...meta("s1", 8), plan_name: "p1", title: "Spec", repo: "", today: [], requirements: ["old"], constraints: [], priority: 0, from: ["p1"] }],
    },
    point: { seq: 0, items: [] }, feedback: { seq: 0, items: [] },
  },
  graph: {
    nodes: [node("idea", "i1", "Old"), node("plan", "p1", "p1"), node("specification", "s1", "Spec", ["p1"])],
    roots: ["i1", "p1"],
  },
}
const REFUSAL = "stale edit\n- title: Old\n+ title: Other"

let refuseEdits = false

beforeEach(() => {
  refuseEdits = false
  api.callFactory.mockImplementation(async (action: string, params: { op?: string }) => {
    if (action === "brainstorm.get") return BRAINSTORM
    if (action === "brainstorm.call" && refuseEdits && params.op === "edit") throw new api.ApiError(REFUSAL, 409, "refused")
    if (action === "brainstorm.call") return {}
    throw new api.ApiError("unknown", 404, "not_found")
  })
})

afterEach(() => {
  cleanup()
  api.callFactory.mockReset()
})

const sentCalls = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.call").map(([, params]) => params)
const card = (title: string) => within(screen.getByRole("group", { name: title }))
const typeAndEnter = (label: string, text: string) => {
  const editor = screen.getByRole("textbox", { name: label })
  fireEvent.change(editor, { target: { value: text } })
  fireEvent.keyDown(editor, { key: "Enter" })
}

describe("FactoryBrainstorm edits", () => {
  it("renames, edits a text with a reason, deletes, approves and renames a plan with its specification, and shows a refusal", async () => {
    render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />)
    await screen.findByText("Old")

    fireEvent.click(card("Old").getByRole("button", { name: "Rename" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Rename" }), { target: { value: "New" } })
    typeAndEnter("Reason", "clearer")
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "idea", op: "edit", id: "i1", based_on_seq: 5, data: { title: "New" }, reason: "clearer" },
    ))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "Rename" })).toBeNull())

    fireEvent.click(card("p1").getByRole("button", { name: "Spec" }))
    fireEvent.click(card("p1").getByRole("button", { name: "Requirements" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Requirements" }), { target: { value: "a\n\n b " } })
    typeAndEnter("Reason", "sharper")
    await waitFor(() => expect(sentCalls()).toContainEqual(expect.objectContaining(
      { record: "specification", op: "edit", id: "s1", based_on_seq: 8, data: { requirements: ["a", "b"] }, reason: "sharper" },
    )))

    fireEvent.click(card("Old").getAllByRole("button", { name: "Delete" })[0])
    fireEvent.click(within(screen.getByRole("group", { name: "Delete Old?" })).getByRole("button", { name: "Yes" }))
    await waitFor(() => expect(sentCalls()).toContainEqual({ repo: REF.repo, record: "idea", op: "purge", id: "i1" }))

    fireEvent.click(card("p1").getAllByRole("button", { name: "Delete" })[1])
    fireEvent.click(within(screen.getByRole("group", { name: "Delete Spec?" })).getByRole("button", { name: "Yes" }))
    await waitFor(() => expect(sentCalls()).toContainEqual({ repo: REF.repo, record: "specification", op: "purge", id: "s1" }))

    fireEvent.click(card("p1").getByRole("button", { name: "Approve plan" }))
    await waitFor(() => expect(sentCalls()).toContainEqual(expect.objectContaining(
      { record: "plan", op: "edit", id: "p1", based_on_seq: 6, data: { approved: "yes" } },
    )))

    fireEvent.click(card("p1").getAllByRole("button", { name: "Rename" })[0])
    typeAndEnter("Rename", "q")
    await waitFor(() => expect(sentCalls()).toContainEqual(expect.objectContaining(
      { record: "specification", op: "edit", id: "s1", data: { plan_name: "q" } },
    )))
    expect(sentCalls()).toContainEqual(expect.objectContaining({ record: "plan", op: "edit", id: "p1", data: { plan_name: "q" } }))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "Rename" })).toBeNull())

    refuseEdits = true
    fireEvent.click(card("Old").getByRole("button", { name: "Rename" }))
    typeAndEnter("Rename", "Other")
    expect((await screen.findByRole("alert")).textContent).toBe(REFUSAL)
    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }))
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it.each([
    { parked: "no" as const, section: "Ideas 1", button: "Park", sent: "yes" },
    { parked: "yes" as const, section: "Parked 1", button: "Unpark", sent: "no" },
  ])("$button sends the idea's parked flag as an edit", async ({ parked, section, button, sent }) => {
    const idea = { ...BRAINSTORM.logs.idea.items[0], parked }
    const brainstorm = { ...BRAINSTORM, logs: { ...BRAINSTORM.logs, idea: { seq: 5, items: [idea] } } }
    api.callFactory.mockImplementation(async (action: string) => (action === "brainstorm.get" ? brainstorm : {}))
    render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />)
    const sectionToggle = await screen.findByRole("button", { name: section })
    if (sectionToggle.getAttribute("aria-expanded") === "false") fireEvent.click(sectionToggle)

    fireEvent.click(card("Old").getByRole("button", { name: button }))
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "idea", op: "edit", id: "i1", based_on_seq: 5, data: { parked: sent } },
    ))
  })

  const renderWithPlan = async (changes: Partial<Brainstorm["logs"]["plan"]["items"][number]>) => {
    const plan = { ...BRAINSTORM.logs.plan.items[0], ...changes }
    const brainstorm = { ...BRAINSTORM, logs: { ...BRAINSTORM.logs, plan: { seq: 6, items: [plan] } } }
    api.callFactory.mockImplementation(async (action: string) => (action === "brainstorm.get" ? brainstorm : {}))
    render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />)
    await screen.findByText("p1")
    return within(screen.getByRole("group", { name: "p1" }))
  }

  it.each([
    { architect: "no" as const, button: "Ask for the architect", sent: "yes" },
    { architect: "yes" as const, button: "Skip the architect", sent: "no" },
  ])("$button sends the plan's architect flag as an edit", async ({ architect, button, sent }) => {
    const planCard = await renderWithPlan({ architect })
    fireEvent.click(planCard.getByRole("button", { name: button }))
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "plan", op: "edit", id: "p1", based_on_seq: 6, data: { architect: sent } },
    ))
  })

  it("disables the architect toggle on an approved plan", async () => {
    const planCard = await renderWithPlan({ approved: "yes", architect: "yes" })
    expect((planCard.getByRole("button", { name: "Skip the architect" }) as HTMLButtonElement).disabled).toBe(true)
    expect((planCard.getByRole("button", { name: "Withdraw approval" }) as HTMLButtonElement).disabled).toBe(false)
  })

  it("disables the approve toggle once the approval started the plan", async () => {
    const planCard = await renderWithPlan({ approved: "yes", factory_plans: ["repo/p1"] })
    const toggle = planCard.getByRole("button", { name: "Withdraw approval" }) as HTMLButtonElement
    expect(toggle.disabled).toBe(true)
    expect(toggle.getAttribute("aria-pressed")).toBe("true")
  })
})
