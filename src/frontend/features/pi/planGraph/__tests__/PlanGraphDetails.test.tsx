// Tests of the selected card's strip: which controls a node's `actions` bring, the link list a change sends, and a refused change.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import type { WorkAction, WorkGraph, WorkNode, WorkState } from "agent-factory/answers"
import { PlanGraphDetails, type PlanChanges } from "../PlanGraphDetails"

const plan = (id: string, fields: Partial<WorkNode> = {}): WorkNode => ({
  kind: "plan", id, title: `Title of ${id}`, state: "draft", why: null, progress: null, parent: null, after: [], actions: [], ...fields,
})
const LINKED_PLAN = plan("plan-3", {
  after: [{ id: "plan-1", reason: "needs its: schema", fulfilled: true }, { id: "plan-2", reason: null, fulfilled: false }],
  actions: ["approve", "edit_links"],
})
const WORK: WorkGraph = { nodes: [plan("plan-1", { state: "done" }), plan("plan-2"), LINKED_PLAN, plan("plan-4")] }

type ChangePlan = (planId: string, changes: PlanChanges) => Promise<void>

function renderDetails(node: WorkNode, changePlan: ChangePlan = vi.fn(async () => {})) {
  const work = { nodes: WORK.nodes.map((other) => (other.id === node.id ? node : other)) }
  const callbacks = { onSelect: vi.fn(), onClose: vi.fn() }
  render(<PlanGraphDetails work={work} node={node} figures={[]} changePlan={changePlan} openDetails={null} {...callbacks} />)
  return { changePlan, ...callbacks }
}

const buttonNames = () => screen.getAllByRole("button").map((button) => button.getAttribute("aria-label") ?? button.textContent)
const linkRows = () => within(screen.getByRole("list", { name: "Waits for" })).getAllByRole("listitem").map((row) => row.textContent)
const removeButton = (id: string) => screen.getByRole("button", { name: `Remove link to Title of ${id}` })

afterEach(cleanup)

describe("PlanGraphDetails", () => {
  it.each<{ actions: WorkAction[]; controls: string[] }>([
    { actions: [], controls: [] },
    { actions: ["approve"], controls: ["Approve"] },
    { actions: ["withdraw"], controls: ["Withdraw approval"] },
    { actions: ["edit_links"], controls: ["Add link"] },
  ])("offers only the controls of $actions", ({ actions, controls }) => {
    renderDetails(plan("plan-3", { actions }))
    expect(buttonNames()).toEqual(["Close", ...controls])
  })

  it("shows an unknown state and action as text without a control", () => {
    renderDetails(plan("plan-3", { state: "paused" as WorkState, actions: ["postpone" as WorkAction] }))
    expect(screen.getByText("paused")).toBeInTheDocument()
    expect(screen.getByText("postpone")).toBeInTheDocument()
    expect(buttonNames()).toEqual(["Close"])
  })

  it("adds a link behind the stored ones, whose reasons stay", async () => {
    const { changePlan } = renderDetails(LINKED_PLAN)
    fireEvent.click(screen.getByRole("button", { name: "Add link" }))
    fireEvent.click(await screen.findByRole("option", { name: "Title of plan-4" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Reason" }), { target: { value: " same files " } })
    fireEvent.click(screen.getByRole("button", { name: "Add" }))

    expect(changePlan).toHaveBeenCalledWith("plan-3", { after: ["plan-1: needs its: schema", "plan-2", "plan-4: same files"] })
    await waitFor(() => expect(screen.queryByRole("form", { name: "New link" })).toBeNull())
  })

  it("lists the plans not finished first and finds one of many by typing and Enter", async () => {
    renderDetails(plan("plan-3", { actions: ["edit_links"] }))
    fireEvent.click(screen.getByRole("button", { name: "Add link" }))
    const search = await screen.findByRole("combobox")
    const optionNames = () => screen.getAllByRole("option").map((option) => option.textContent)
    expect(optionNames()).toEqual(["Title of plan-2", "Title of plan-4", "Title of plan-1"])

    fireEvent.change(search, { target: { value: "plan-4" } })
    expect(optionNames()).toEqual(["Title of plan-4"])
    fireEvent.keyDown(search, { key: "Enter" })
    expect(within(screen.getByRole("form", { name: "New link" })).getByText("Title of plan-4")).toBeInTheDocument()
  })

  it("removes a link by sending the others with their reasons", async () => {
    const { changePlan } = renderDetails(LINKED_PLAN)
    fireEvent.click(removeButton("plan-2"))
    expect(changePlan).toHaveBeenCalledWith("plan-3", { after: ["plan-1: needs its: schema"] })
    await waitFor(() => expect(removeButton("plan-1")).toBeEnabled())
  })

  it.each<{ links: string; after: WorkNode["after"]; sent: string[] }>([
    { links: "no other link", after: [], sent: [] },
    { links: "other links", after: LINKED_PLAN.after, sent: ["plan-1: needs its: schema", "plan-2"] },
  ])("frees a stuck plan of a link to a deleted plan, with $links", async ({ after, sent }) => {
    const { changePlan } = renderDetails(plan("plan-3", { state: "stuck", after, actions: ["withdraw", "edit_links"] }))
    const dropButton = screen.getByRole("button", { name: "Drop links to deleted plans" })
    fireEvent.click(dropButton)
    expect(changePlan).toHaveBeenCalledWith("plan-3", { after: sent })
    await waitFor(() => expect(dropButton).toBeEnabled())
  })

  it("starts no second change while one runs, then shows its refusal and keeps the links", async () => {
    let refuse: (reason: Error) => void = () => {}
    const changePlan = vi.fn<ChangePlan>(() => new Promise((_resolve, reject) => { refuse = reject }))
    renderDetails(LINKED_PLAN, changePlan)
    const linksBefore = linkRows()

    fireEvent.click(removeButton("plan-1"))
    fireEvent.click(removeButton("plan-2"))
    fireEvent.click(screen.getByRole("button", { name: "Approve" }))
    expect(changePlan).toHaveBeenCalledTimes(1)

    refuse(new Error("plan-3 has started: its links are history."))
    expect(await screen.findByRole("alert")).toHaveTextContent("plan-3 has started: its links are history.")
    expect(linkRows()).toEqual(linksBefore)
  })

  it("closes the plan picker, then the new link, then itself on Escape", async () => {
    const { onClose } = renderDetails(LINKED_PLAN)
    const trigger = screen.getByRole("button", { name: "Add link" })
    fireEvent.click(trigger)
    fireEvent.keyDown(await screen.findByRole("combobox"), { key: "Escape" })
    await waitFor(() => expect(trigger).toHaveAttribute("aria-expanded", "false"))

    fireEvent.click(trigger)
    fireEvent.click(await screen.findByRole("option", { name: "Title of plan-4" }))
    fireEvent.keyDown(screen.getByRole("textbox", { name: "Reason" }), { key: "Escape" })
    expect(screen.queryByRole("form", { name: "New link" })).toBeNull()
    expect(onClose).not.toHaveBeenCalled()

    fireEvent.keyDown(trigger, { key: "Escape" })
    expect(onClose).toHaveBeenCalledTimes(1)
  })
})
