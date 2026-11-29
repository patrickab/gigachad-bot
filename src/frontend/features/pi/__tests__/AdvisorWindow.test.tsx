import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import type { FactoryAdvisor } from "@/lib/domain/factory"
import { AdvisorWindow, advisorDetail } from "../AdvisorWindow"

vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: ({ content }: { content: string }) => <div>{content}</div> }))

const advisor = (overrides: Partial<FactoryAdvisor> = {}): FactoryAdvisor => ({
  plan: "team/plan", tier: "small", usage: null, context: null, time: 0, doing: null,
  waiting: { waves: 0, questions: 0 }, contracts: [], tasks: [], questions: [], ...overrides,
})

const indexesOf = (text: string, parts: string[]) => parts.map((part) => text.indexOf(part))
const isAscending = (indexes: number[]) => indexes.every((index, i) => index >= 0 && (i === 0 || index > indexes[i - 1]))

afterEach(cleanup)

describe("advisorDetail", () => {
  it("writes contracts, tasks and trimmed questions in order", () => {
    const text = advisorDetail(advisor({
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
    expect(advisorDetail(advisor())).toBe("## Contracts\n\n_none_\n\n## Tasks\n\n_none_\n\n## Questions\n\n_none_")
  })
})

describe("AdvisorWindow", () => {
  it("shows the plan and detail, and closes on Escape", () => {
    const onClose = vi.fn()
    render(<AdvisorWindow advisor={advisor({ tasks: [{ key: "types", title: "feat: types" }] })} onClose={onClose} />)
    const dialog = screen.getByRole("dialog", { name: "Advisor" })
    expect(dialog.textContent).toContain("team/plan")
    expect(dialog.textContent).toContain("feat: types")
    fireEvent.keyDown(window, { key: "Escape" })
    expect(onClose).toHaveBeenCalled()
  })
})
