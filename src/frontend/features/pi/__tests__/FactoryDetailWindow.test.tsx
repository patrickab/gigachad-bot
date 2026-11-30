import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import type { FactoryOrchestrator, FactoryPlan } from "@/lib/domain/factory"
import { FactoryDetailWindow } from "../FactoryDetailWindow"

const callFactory = vi.fn()
vi.mock("@/lib/backend/api", () => ({ callFactory: (...args: unknown[]) => callFactory(...args) }))
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: ({ content }: { content: string }) => <div>{content}</div> }))

const orchestrator: FactoryOrchestrator = {
  wave: "w1", tag: "team/w1", plan: "team/plan", tier: "small", usage: null, context: null, time: 0, doing: null,
  contracts: [{ name: "api", op: { op: "write_doc" } }],
  tasks: [{ key: "types", title: "feat: types" }],
  questions: [{ task: "types", question: "which order?", answer: "cost first" }],
}

afterEach(() => { cleanup(); callFactory.mockReset() })

describe("FactoryDetailWindow", () => {
  it("reads and shows the execution plan of a planner", async () => {
    const plan: FactoryPlan = { store: "team/plan", at: null, goals: [], waves: [], execution: { at: "2024-01-01T09:30:00", by: "planner", waves: [
      { tag: "m1/a", title: "first wave", goals: [], scope: "", after: [], reading: [], tasks: [], orchestrated: true, state: "planned", wave: null, waits: [] },
    ] } }
    callFactory.mockResolvedValue(plan)
    render(<FactoryDetailWindow target={{ kind: "planner", id: "team/plan" }} orchestrators={[]} onClose={() => {}} />)
    expect(await screen.findByText(/### m1\/a: first wave/)).toBeTruthy()
    expect(callFactory).toHaveBeenCalledWith("plans.get", { plan: "team/plan" })
    expect(screen.getByRole("dialog", { name: "Planner" }).textContent).toContain("team/plan")
  })

  it("shows a failed reviewer read", async () => {
    callFactory.mockRejectedValue(new Error("wave w9 not found"))
    render(<FactoryDetailWindow target={{ kind: "reviewer", id: "w9" }} orchestrators={[]} onClose={() => {}} />)
    expect((await screen.findByRole("alert")).textContent).toBe("wave w9 not found")
    expect(callFactory).toHaveBeenCalledWith("waves.get", { id: "w9" })
  })

  it("shows the listed orchestrator and closes on Escape", () => {
    const onClose = vi.fn()
    render(<FactoryDetailWindow target={{ kind: "orchestrator", id: "w1" }} orchestrators={[orchestrator]} onClose={onClose} />)
    const text = screen.getByRole("dialog", { name: "Orchestrator" }).textContent ?? ""
    for (const part of ["team/w1", "**api**", "feat: types", "which order?"]) expect(text).toContain(part)
    fireEvent.keyDown(window, { key: "Escape" })
    expect(onClose).toHaveBeenCalled()
  })

  it("renders nothing without a listed orchestrator", () => {
    render(<FactoryDetailWindow target={{ kind: "orchestrator", id: "w2" }} orchestrators={[orchestrator]} onClose={() => {}} />)
    expect(screen.queryByRole("dialog")).toBeNull()
  })
})
