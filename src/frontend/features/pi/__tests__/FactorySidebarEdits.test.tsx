import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { Chain, ChainRef } from "@/lib/domain/chain"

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
const idea = (id: string, seq: number, title: string, priority: number) => ({ ...meta(id, seq), title, text: "", priority })
const decision = (id: string, seq: number, title: string, priority: number) =>
  ({ ...meta(id, seq), title, text: "", closes_points: [], priority })
const spec = (id: string, seq: number, title: string, priority: number) =>
  ({ ...meta(id, seq), plan_name: "p", title, today: [], requirements: [], constraints: [], priority })

function chainOf(logs: Partial<{ [K in keyof Chain["logs"]]: Chain["logs"][K]["items"] }>): Chain {
  const log = <T,>(items: T[] = []) => ({ seq: 20, items })
  return {
    repo: REF.repo, store: REF.store,
    logs: {
      idea: log(logs.idea), point: log(logs.point), decision: log(logs.decision),
      plan: log(logs.plan), specification: log(logs.specification),
    },
  }
}

const PLAN_P = { ...meta("plan-p", 6), plan_name: "p", approved: "no" as const, priority: 0 }

let chain: Chain
let refuseEdits = false

beforeEach(() => {
  const store: Record<string, string> = {}
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => store[key] ?? null,
    setItem: (key: string, value: string) => { store[key] = value },
    removeItem: (key: string) => { delete store[key] },
  })
  refuseEdits = false
  api.callFactory.mockImplementation(async (action: string, params: { tool?: string }) => {
    if (action === "chain.get") return chain
    if (action === "chain.call" && refuseEdits && params.tool?.endsWith("_edit")) {
      throw new api.ApiError("stale edit\n- title: Old\n+ title: Other", 409, "refused")
    }
    if (action === "chain.call") return {}
    if (action === "chain.flush") return { plan: "p", goals: 2 }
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
const sentTool = (tool: string) => sentCalls("chain.call").filter((params) => params.tool === tool)

describe("FactorySidebar edits", () => {
  it("renames an idea, and on a refusal shows the diff and keeps the typed text", async () => {
    chain = chainOf({ idea: [idea("idea-1", 5, "Old", 2)] })
    render(<FactorySidebar chainRef={REF} />)
    await openGroup("Ideas")
    fireEvent.click(button("Rename"))
    typeAndEnter("Rename", "New")
    await waitFor(() => expect(sentTool("idea_edit")).toEqual([
      { repo: REF.repo, tool: "idea_edit", args: { id: "idea-1", based_on_seq: 5, title: "New" } },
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

  it("adds an idea and a specification on top, and saves requirements one per line", async () => {
    chain = chainOf({
      idea: [idea("i2", 2, "Two", 2), idea("i1", 1, "One", 1)],
      plan: [PLAN_P],
      specification: [spec("s", 7, "s", 4)],
    })
    render(<FactorySidebar chainRef={REF} />)
    await openGroup("Ideas")
    fireEvent.click(button("Add idea"))
    typeAndEnter("Title", "Fresh")
    await waitFor(() => expect(sentTool("idea_add")[0]?.args).toEqual({ title: "Fresh", text: "", priority: 3 }))

    await openGroup("Plans")
    fireEvent.click(button("Add specification"))
    typeAndEnter("Specification title", "Spec")
    await waitFor(() => expect(sentTool("specification_add")[0]?.args).toEqual({
      plan_name: "p", title: "Spec", today: [], requirements: [], constraints: [], priority: 5,
    }))

    fireEvent.click(button("p"))
    fireEvent.click(button("s"))
    fireEvent.click(button("Requirements"))
    typeAndEnter("Requirements", "a\n\n b ")
    await waitFor(() => expect(sentTool("specification_edit")[0]?.args).toEqual({ id: "s", based_on_seq: 7, requirements: ["a", "b"] }))
  })

  it("approves, flushes and renames a plan with its specifications", async () => {
    chain = chainOf({ plan: [PLAN_P], specification: [spec("s1", 8, "One", 1), spec("s2", 9, "Two", 0)] })
    render(<FactorySidebar chainRef={REF} />)
    await openGroup("Plans")
    expect(button("Flush plan")).toBeDisabled()

    chain = chainOf({ plan: [{ ...PLAN_P, seq: 10, approved: "yes" }], specification: chain.logs.specification.items })
    fireEvent.click(button("Approve plan"))
    await waitFor(() => expect(button("Flush plan")).toBeEnabled())
    expect(sentTool("plan_edit")[0]?.args).toEqual({ id: "plan-p", based_on_seq: 6, approved: "yes" })

    fireEvent.click(button("Flush plan"))
    await waitFor(() => expect(sentCalls("chain.flush")).toEqual([{ repo: REF.repo, plan_name: "p" }]))

    fireEvent.click(button("Rename"))
    typeAndEnter("Rename", "q")
    await waitFor(() => expect(sentTool("specification_edit")).toHaveLength(2))
    expect(sentTool("plan_edit")[1]?.args).toEqual({ id: "plan-p", based_on_seq: 10, plan_name: "q" })
    expect(sentTool("specification_edit").map((params) => params.args)).toEqual([
      { id: "s1", based_on_seq: 8, plan_name: "q" },
      { id: "s2", based_on_seq: 9, plan_name: "q" },
    ])
  })

  it("reorders decisions by drag and deletes an idea after confirming", async () => {
    chain = chainOf({
      decision: [decision("d1", 1, "First", 3), decision("d2", 2, "Second", 2), decision("d3", 3, "Third", 1)],
      idea: [idea("idea-x", 4, "Doomed", 0)],
    })
    render(<FactorySidebar chainRef={REF} />)
    await openGroup("Decisions")
    const wrapperOf = (title: string) => button(title).closest("[draggable]")!
    fireEvent.dragStart(wrapperOf("Third"))
    fireEvent.dragOver(wrapperOf("First"))
    fireEvent.drop(wrapperOf("First"))
    await waitFor(() => expect(sentTool("decision_edit").map((params) => params.args)).toContainEqual(
      { id: "d3", based_on_seq: 3, priority: 4 },
    ))

    await openGroup("Ideas")
    fireEvent.click(screen.getAllByRole("button", { name: "Delete" })[0])
    fireEvent.click(button("No"))
    expect(sentTool("idea_purge")).toEqual([])

    fireEvent.click(screen.getAllByRole("button", { name: "Delete" })[0])
    expect(screen.getByRole("group", { name: "Delete Doomed?" })).toBeInTheDocument()
    fireEvent.click(button("Yes"))
    await waitFor(() => expect(sentTool("idea_purge")).toEqual([{ repo: REF.repo, tool: "idea_purge", args: { id: "idea-x" } }]))
  })
})
