import { render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { MermaidDiagram } from "../src/MermaidDiagram.tsx"

describe("MermaidDiagram", () => {
  it("draws a flowchart and typesets the formula in its label", async () => {
    const { container } = render(<MermaidDiagram code={'flowchart LR\n  A["$$x^2$$"] --> B[Result]'} theme="dark" />)

    await waitFor(() => expect(container.querySelector(".gc-diagram svg")).not.toBeNull())
    expect(screen.getByText("Result")).toBeInTheDocument()
    expect(container.querySelector(".gc-diagram svg")?.textContent).not.toContain("$$")
  })

  it("shows the source of a diagram that does not parse", async () => {
    const { container } = render(<MermaidDiagram code={"flowchart LR\n  A[broken -->"} theme="dark" />)

    await waitFor(() => expect(container.querySelector(".gc-code")).not.toBeNull())
    expect(container.textContent).toContain("A[broken -->")
  })
})
