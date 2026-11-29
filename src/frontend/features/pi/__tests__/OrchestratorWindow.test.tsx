import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import type { FactoryOrchestrator } from "@/lib/domain/factory"
import { OrchestratorWindow, orchestratorDetail } from "../OrchestratorWindow"

vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: ({ content }: { content: string }) => <div>{content}</div> }))

const orchestrator = (overrides: Partial<FactoryOrchestrator> = {}): FactoryOrchestrator => ({
  wave: "w1", tag: "team/w1", plan: "team/plan", tier: "small", usage: null, context: null, time: 0, doing: null,
  contracts: [], tasks: [], questions: [], ...overrides,
})

const indexesOf = (text: string, parts: string[]) => parts.map((part) => text.indexOf(part))
const isAscending = (indexes: number[]) => indexes.every((index, i) => index >= 0 && (i === 0 || index > indexes[i - 1]))

afterEach(cleanup)

describe("orchestratorDetail", () => {
  it("writes contracts, tasks and trimmed questions in order", () => {
    const text = orchestratorDetail(orchestrator({
      contracts: [{ name: "api", op: { op: "write_doc", text: "T" } }, { name: "ui", op: { op: "add", path: "row" } }],
      tasks: [{ key: "types", title: "feat: types" }, { key: "outline", title: "feat: outline" }],
      questions: [{ task: "outline", question: " which order? ", answer: " cost first " }, { task: "types", question: "optional?", answer: "" }],
    }))
    expect(isAscending(indexesOf(text, ["## Contracts", "## Tasks", "## Questions"]))).toBe(true)
    expect(isAscending(indexesOf(text, ["**api**", "```json\n{", '"op": "write_doc"', "**ui**"]))).toBe(true)
    expect(isAscending(indexesOf(text, ["- **types** feat: types\n- **outline** feat: outline"]))).toBe(true)
    expect(isAscending(indexesOf(text, ["**← task outline asks**\n\nwhich order?\n\n**→ answer**\n\ncost first", "**← task types asks**"]))).toBe(true)
    expect(text).toContain("optional?\n\n**→ answer**\n\n_none yet_")
  })

  it("marks empty sections", () => {
    expect(orchestratorDetail(orchestrator())).toBe("## Contracts\n\n_none_\n\n## Tasks\n\n_none_\n\n## Questions\n\n_none_")
  })
})

describe("OrchestratorWindow", () => {
  it("shows the wave's tag and detail, and closes on Escape", () => {
    const onClose = vi.fn()
    render(<OrchestratorWindow orchestrator={orchestrator({
      contracts: [{ name: "api", op: { op: "write_doc" } }],
      tasks: [{ key: "types", title: "feat: types" }],
      questions: [{ task: "types", question: "which order?", answer: "cost first" }, { task: "types", question: "optional?", answer: "" }],
    })} onClose={onClose} />)
    const dialog = screen.getByRole("dialog", { name: "Orchestrator" })
    expect(dialog.textContent).toContain("team/w1")
    expect(dialog.textContent).toContain("feat: types")
    expect(isAscending(indexesOf(dialog.textContent ?? "", ["## Contracts", "## Tasks", "## Questions"]))).toBe(true)
    expect(dialog.textContent).not.toMatch(/advisor/i)
    fireEvent.keyDown(window, { key: "Escape" })
    expect(onClose).toHaveBeenCalled()
  })
})
