import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { Brainstorm, BrainstormRef } from "@/lib/domain/brainstorm"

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
const idea = (id: string, seq: number, title: string, priority: number) => ({ ...meta(id, seq), title, text: "", priority })
const decision = (id: string, seq: number, title: string, priority: number) =>
  ({ ...meta(id, seq), title, text: "", closes_questions: [], ideas: [], priority })
const spec = (id: string, seq: number, title: string, priority: number) =>
  ({ ...meta(id, seq), plan_name: "p", title, ideas: [], today: [], requirements: [], constraints: [], priority })

function brainstormOf(logs: Partial<{ [K in keyof Brainstorm["logs"]]: Brainstorm["logs"][K]["items"] }>): Brainstorm {
  const log = <T,>(items: T[] = []) => ({ seq: 20, items })
  return {
    repo: REF.repo, store: REF.store,
    logs: {
      idea: log(logs.idea), question: log(logs.question), decision: log(logs.decision),
      plan: log(logs.plan), specification: log(logs.specification),
    },
    tree: { plans: [], ideas: [], questions: [], decisions: [] },
  }
}

const PLAN_P = { ...meta("plan-p", 6), plan_name: "p", approved: "no" as const, priority: 0 }

let brainstorm: Brainstorm
let refuseEdits = false
let refuseFlush = false
const FLUSH_REFUSAL = "brainstorm.flush: the plan backlog has open questions: question-3 (Which table?)"

beforeEach(() => {
  const store: Record<string, string> = {}
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => store[key] ?? null,
    setItem: (key: string, value: string) => { store[key] = value },
    removeItem: (key: string) => { delete store[key] },
  })
  refuseEdits = false
  refuseFlush = false
  api.callFactory.mockImplementation(async (action: string, params: { op?: string }) => {
    if (action === "brainstorm.get") return brainstorm
    if (action === "brainstorm.call" && refuseEdits && params.op === "edit") {
      throw new api.ApiError("stale edit\n- title: Old\n+ title: Other", 409, "refused")
    }
    if (action === "brainstorm.call") return {}
    if (action === "brainstorm.flush" && refuseFlush) throw new api.ApiError(FLUSH_REFUSAL, 409, "refused")
    if (action === "brainstorm.flush") return { store: "repo/p", plan_name: "p", at: "2025-01-02", goals: ["g1", "g2"], changed: true }
    throw new api.ApiError("no plan", 404, "not_found")
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  api.callFactory.mockReset()
})

const button = (name: string | RegExp) => screen.getByRole("button", { name })
const openGroup = async (label: string) => {
  const group = await screen.findByRole("button", { name: new RegExp(`^${label} \\d`) })
  fireEvent.click(group)
}
const typeAndEnter = (label: string, text: string) => {
  const editor = screen.getByRole("textbox", { name: label })
  fireEvent.change(editor, { target: { value: text } })
  fireEvent.keyDown(editor, { key: "Enter" })
}
const sentCalls = (action: string) =>
  api.callFactory.mock.calls.filter(([called]) => called === action).map(([, params]) => params)
const sentOp = (record: string, op: string) =>
  sentCalls("brainstorm.call").filter((params) => params.record === record && params.op === op)

describe("FactorySidebar edits", () => {
  it("renames an idea, and on a refusal shows the diff and keeps the typed text", async () => {
    brainstorm = brainstormOf({ idea: [idea("idea-1", 5, "Old", 2)] })
    render(<FactoryBrainstorm brainstormRef={REF} />)
    await openGroup("Ideas")
    fireEvent.click(button("Rename"))
    typeAndEnter("Rename", "New")
    await waitFor(() => expect(sentOp("idea", "edit")).toEqual([
      { repo: REF.repo, record: "idea", op: "edit", id: "idea-1", based_on_seq: 5, data: { title: "New" } },
    ]))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "Rename" })).toBeNull())

    refuseEdits = true
    fireEvent.click(button("Rename"))
    typeAndEnter("Rename", "New")
    const alert = await screen.findByRole("alert")
    expect(alert.textContent).toBe("stale edit\n- title: Old\n+ title: Other")
    expect(alert.className).toContain("whitespace-pre-wrap")
    expect(screen.getByRole("textbox", { name: "Rename" })).toHaveValue("New")
  })

  it("sends the typed reason with a rename, and no reason key without one", async () => {
    brainstorm = brainstormOf({ idea: [idea("idea-1", 5, "Old", 2)] })
    render(<FactoryBrainstorm brainstormRef={REF} />)
    await openGroup("Ideas")
    fireEvent.click(button("Rename"))
    fireEvent.change(screen.getByRole("textbox", { name: "Rename" }), { target: { value: "New" } })
    typeAndEnter("Reason", "clearer")
    await waitFor(() => expect(sentOp("idea", "edit")).toEqual([
      { repo: REF.repo, record: "idea", op: "edit", id: "idea-1", based_on_seq: 5, data: { title: "New" }, reason: "clearer" },
    ]))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "Rename" })).toBeNull())

    fireEvent.click(button("Rename"))
    typeAndEnter("Rename", "Newer")
    await waitFor(() => expect(sentOp("idea", "edit")).toHaveLength(2))
    expect(sentOp("idea", "edit")[1]).not.toHaveProperty("reason")
  })

  it("shows a refused flush inside the plan card until dismissed or flushed", async () => {
    brainstorm = brainstormOf({ plan: [{ ...PLAN_P, approved: "yes" }] })
    render(<FactoryBrainstorm brainstormRef={REF} />)
    await openGroup("Plans")
    refuseFlush = true
    fireEvent.click(button("Flush plan"))
    const alert = await screen.findByText(FLUSH_REFUSAL)
    expect(screen.getAllByText(FLUSH_REFUSAL)).toHaveLength(1)
    expect(alert.parentElement?.closest(".min-w-0.flex-1")?.contains(button("Flush plan"))).toBe(true)

    fireEvent.click(button("Dismiss"))
    expect(screen.queryByText(FLUSH_REFUSAL)).toBeNull()

    fireEvent.click(button("Flush plan"))
    await screen.findByText(FLUSH_REFUSAL)
    refuseFlush = false
    fireEvent.click(button("Flush plan"))
    await waitFor(() => expect(screen.queryByText(FLUSH_REFUSAL)).toBeNull())
  })

  it("adds an idea and a specification on top, and saves requirements one per line", async () => {
    brainstorm = brainstormOf({
      idea: [idea("i2", 2, "Two", 2), idea("i1", 1, "One", 1)],
      plan: [PLAN_P],
      specification: [spec("s", 7, "s", 4)],
    })
    render(<FactoryBrainstorm brainstormRef={REF} />)
    await openGroup("Ideas")
    fireEvent.click(button("Add idea"))
    typeAndEnter("Title", "Fresh")
    await waitFor(() => expect(sentOp("idea", "add")[0]?.data).toEqual({ title: "Fresh", text: "", priority: 3 }))

    await openGroup("Plans")
    fireEvent.click(button("Add specification"))
    typeAndEnter("Specification title", "Spec")
    await waitFor(() => expect(sentOp("specification", "add")[0]?.data).toEqual({
      plan_name: "p", title: "Spec", ideas: [], today: [], requirements: [], constraints: [], priority: 5,
    }))

    fireEvent.click(button("p"))
    fireEvent.click(button("s"))
    fireEvent.click(button("Requirements"))
    typeAndEnter("Requirements", "a\n\n b ")
    await waitFor(() => expect(sentOp("specification", "edit")[0]).toMatchObject({ id: "s", based_on_seq: 7, data: { requirements: ["a", "b"] } }))
  })

  it("approves, flushes and renames a plan with its specifications", async () => {
    brainstorm = brainstormOf({ plan: [PLAN_P], specification: [spec("s1", 8, "One", 1), spec("s2", 9, "Two", 0)] })
    render(<FactoryBrainstorm brainstormRef={REF} />)
    await openGroup("Plans")
    expect(button("Flush plan")).toBeDisabled()

    brainstorm = brainstormOf({ plan: [{ ...PLAN_P, seq: 10, approved: "yes" }], specification: brainstorm.logs.specification.items })
    fireEvent.click(button("Approve plan"))
    await waitFor(() => expect(button("Flush plan")).toBeEnabled())
    expect(sentOp("plan", "edit")[0]).toMatchObject({ id: "plan-p", based_on_seq: 6, data: { approved: "yes" } })

    fireEvent.click(button("Flush plan"))
    await waitFor(() => expect(sentCalls("brainstorm.flush")).toEqual([{ repo: REF.repo, plan_name: "p" }]))

    fireEvent.click(button("Rename"))
    typeAndEnter("Rename", "q")
    await waitFor(() => expect(sentOp("specification", "edit")).toHaveLength(2))
    expect(sentOp("plan", "edit")[1]).toMatchObject({ id: "plan-p", based_on_seq: 10, data: { plan_name: "q" } })
    expect(sentOp("specification", "edit").map(({ id, based_on_seq, data }) => ({ id, based_on_seq, data }))).toEqual([
      { id: "s1", based_on_seq: 8, data: { plan_name: "q" } },
      { id: "s2", based_on_seq: 9, data: { plan_name: "q" } },
    ])
  })

  it("reorders decisions by drag and deletes an idea after confirming", async () => {
    brainstorm = brainstormOf({
      decision: [decision("d1", 1, "First", 3), decision("d2", 2, "Second", 2), decision("d3", 3, "Third", 1)],
      idea: [idea("idea-x", 4, "Doomed", 0)],
    })
    render(<FactoryBrainstorm brainstormRef={REF} />)
    await openGroup("Decisions")
    const wrapperOf = (title: string) => button(title).closest("[draggable]")!
    fireEvent.dragStart(wrapperOf("Third"))
    fireEvent.dragOver(wrapperOf("First"))
    fireEvent.drop(wrapperOf("First"))
    await waitFor(() => expect(sentOp("decision", "edit")).toContainEqual(
      { repo: REF.repo, record: "decision", op: "edit", id: "d3", based_on_seq: 3, data: { priority: 4 } },
    ))

    await openGroup("Ideas")
    fireEvent.click(screen.getAllByRole("button", { name: "Delete" })[0])
    fireEvent.click(button("No"))
    expect(sentOp("idea", "purge")).toEqual([])

    fireEvent.click(screen.getAllByRole("button", { name: "Delete" })[0])
    expect(screen.getByRole("group", { name: "Delete Doomed?" })).toBeInTheDocument()
    fireEvent.click(button("Yes"))
    await waitFor(() => expect(sentOp("idea", "purge")).toEqual([{ repo: REF.repo, record: "idea", op: "purge", id: "idea-x" }]))
  })
})
