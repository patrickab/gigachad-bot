/** Tests of `MermaidDiagram` with the real mermaid library: drawing, the fallback to the source, and a source that streams in. */
import { render, screen, waitFor } from "@testing-library/react"
import mermaid from "mermaid"
import { describe, expect, it, vi } from "vitest"
import type { DiagramFrameProps } from "../src/diagramFrame.ts"
import { MermaidDiagram } from "../src/MermaidDiagram.tsx"

const Frame = ({ children }: DiagramFrameProps) => <div>{children}</div>

const FRAME_MS = 16
const PREFIX_COUNT = 20

describe("MermaidDiagram", () => {
  it("draws a flowchart and typesets the formula in its label", async () => {
    const { container } = render(<MermaidDiagram code={'flowchart LR\n  A["$$x^2$$"] --> B[Result]'} theme="dark" Frame={Frame} />)

    await waitFor(() => expect(container.querySelector(".gc-mermaid svg")).not.toBeNull())
    expect(screen.getByText("Result")).toBeInTheDocument()
    expect(container.querySelector(".gc-mermaid svg")?.textContent).not.toContain("$$")
  })

  it("shows the source of a diagram that does not parse", async () => {
    const { container } = render(<MermaidDiagram code={"flowchart LR\n  A[broken -->"} theme="dark" Frame={Frame} />)

    await waitFor(() => expect(container.querySelector(".gc-code")).not.toBeNull())
    expect(container.textContent).toContain("A[broken -->")
  })

  it("shows a growing source as code and draws it once it rests", async () => {
    const nodeLines = Array.from({ length: PREFIX_COUNT }, (_, index) => `  N${index} --> N${index + 1}[Step ${index + 1}]`)
    const prefixes = nodeLines.map((_, index) => ["flowchart LR", ...nodeLines.slice(0, index + 1)].join("\n"))
    const parse = vi.spyOn(mermaid, "parse")
    const { container, rerender } = render(<MermaidDiagram code={prefixes[0]} theme="dark" Frame={Frame} />)

    for (const prefix of prefixes.slice(1)) {
      await new Promise((resolve) => setTimeout(resolve, FRAME_MS))
      rerender(<MermaidDiagram code={prefix} theme="dark" Frame={Frame} />)
      expect(container.querySelector(".gc-code")?.textContent).toContain("N0 --> N1[Step 1]")
    }

    await waitFor(() => expect(container.querySelector(".gc-mermaid svg")?.textContent).toContain(`Step ${PREFIX_COUNT}`))
    expect(parse.mock.calls.length).toBeLessThanOrEqual(2)
  })
})
