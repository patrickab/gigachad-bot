// Tests of the Brainstorm tab's edits, each asserted through the `brainstorm.call` it sends: rename, texts with a reason, delete,
// park, the plan approval controls (architect switch, Approve / Withdraw approval), answering an open question, and a refusal
// shown on its own card.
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
  it("renames, edits a text with a reason, deletes, approves and renames a plan with its specification", async () => {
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

    fireEvent.click(card("p1").getByRole("button", { name: "Approve" }))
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
  })

  it("shows a refused call's message inside its card until dismissed, across a re-read", async () => {
    render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />)
    await screen.findByText("Old")
    refuseEdits = true
    fireEvent.click(card("Old").getByRole("button", { name: "Rename" }))
    typeAndEnter("Rename", "Other")
    expect((await card("Old").findByRole("alert")).textContent).toBe(REFUSAL)
    expect(screen.getAllByRole("alert")).toHaveLength(1)

    const readCount = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.get").length
    const readsBefore = readCount()
    fireEvent.click(card("p1").getAllByRole("button", { name: "Delete" })[1])
    fireEvent.click(within(screen.getByRole("group", { name: "Delete Spec?" })).getByRole("button", { name: "Yes" }))
    await waitFor(() => expect(readCount()).toBeGreaterThan(readsBefore))
    expect(card("Old").getByRole("alert").textContent).toBe(REFUSAL)
    expect(card("p1").queryByRole("alert")).toBeNull()

    fireEvent.click(card("Old").getByRole("button", { name: "Dismiss" }))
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
    { architect: "no" as const, sent: "yes" },
    { architect: "yes" as const, sent: "no" },
  ])("the architect switch of an unapproved plan sends architect $sent", async ({ architect, sent }) => {
    const planCard = await renderWithPlan({ architect })
    expect(planCard.getByRole("button", { name: "Approve" })).toBeTruthy()
    fireEvent.click(planCard.getByRole("switch", { name: "architect" }))
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "plan", op: "edit", id: "p1", based_on_seq: 6, data: { architect: sent } },
    ))
  })

  it("an approved, not started plan fixes the switch and withdraws its approval", async () => {
    const planCard = await renderWithPlan({ approved: "yes", architect: "yes" })
    expect((planCard.getByRole("switch", { name: "architect" }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(planCard.getByRole("button", { name: "Withdraw approval" }))
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "plan", op: "edit", id: "p1", based_on_seq: 6, data: { approved: "no" } },
    ))
  })

  it("a started plan shows no approval controls", async () => {
    const planCard = await renderWithPlan({ approved: "yes", factory_plans: ["repo/p1"] })
    expect(planCard.queryByRole("switch", { name: "architect" })).toBeNull()
    expect(planCard.queryByRole("button", { name: /^(Approve|Withdraw approval)$/ })).toBeNull()
  })

  describe("answering an open question", () => {
    const QUESTION = { ...meta("q1", 3), title: "Which?", text: "", from: ["i1"] }
    const withQuestion: Brainstorm = {
      ...BRAINSTORM,
      logs: { ...BRAINSTORM.logs, question: { seq: 3, items: [QUESTION] } },
      graph: { ...BRAINSTORM.graph, nodes: [...BRAINSTORM.graph.nodes, node("question", "q1", "Which?", ["i1"])] },
    }
    const renderQuestion = async (refusal: string | null = null) => {
      api.callFactory.mockImplementation(async (action: string, params: { op?: string }) => {
        if (action === "brainstorm.get") return withQuestion
        if (refusal !== null && params.op === "add") throw new api.ApiError(refusal, 409, "refused")
        return {}
      })
      render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />)
      await screen.findByText("Which?")
      return card("Old").getByRole("textbox", { name: "Answer" }) as HTMLTextAreaElement
    }
    const addCalls = () => sentCalls().filter((params) => params.op === "add")

    it("Enter records the answer as a decision from the question and its ideas, then clears the field", async () => {
      const answer = await renderQuestion()
      fireEvent.change(answer, { target: { value: "\n  Yes, this one \nbecause\n it fits \n" } })
      fireEvent.keyDown(answer, { key: "Enter" })
      await waitFor(() => expect(addCalls()).toEqual([{
        repo: REF.repo, record: "decision", op: "add", data: { title: "Yes, this one", text: "because\n it fits", from: ["q1", "i1"] },
      }]))
      await waitFor(() => expect(answer.value).toBe(""))
    })

    it("Shift+Enter, Esc, blur and a blank answer send nothing; Esc clears the draft and blur keeps it", async () => {
      const answer = await renderQuestion()
      fireEvent.change(answer, { target: { value: "draft" } })
      fireEvent.keyDown(answer, { key: "Enter", shiftKey: true })
      fireEvent.blur(answer)
      expect(answer.value).toBe("draft")
      fireEvent.keyDown(answer, { key: "Escape" })
      expect(answer.value).toBe("")
      fireEvent.change(answer, { target: { value: " \n  " } })
      fireEvent.keyDown(answer, { key: "Enter" })
      expect(addCalls()).toEqual([])
    })

    it("a refused answer keeps the draft and shows the message on its card", async () => {
      const answer = await renderQuestion("no such question")
      fireEvent.change(answer, { target: { value: "Yes" } })
      fireEvent.keyDown(answer, { key: "Enter" })
      expect((await card("Old").findByRole("alert")).textContent).toBe("no such question")
      expect(card("p1").queryByRole("alert")).toBeNull()
      expect(answer.value).toBe("Yes")
    })
  })
})
