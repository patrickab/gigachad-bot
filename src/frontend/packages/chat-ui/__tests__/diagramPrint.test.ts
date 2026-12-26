/** A diagram drawn for paper, with the real mermaid library. */
import { expect, it } from "vitest"
import { drawDiagramForPrint } from "../src/diagramPrint.ts"
import { loadMarkmap } from "../src/MarkmapDiagram.tsx"

it("draws a mermaid fence as an SVG with its size", async () => {
  const { svg, width, height } = await drawDiagramForPrint("```mermaid\nflowchart LR\n  A[Start] --> B[Result]\n```")
  expect(svg).toMatch(/^<svg/)
  expect(svg).toContain("Result")
  expect(Math.min(width, height)).toBeGreaterThan(0)
})

it("refuses what is no diagram", async () => {
  await expect(drawDiagramForPrint("# Notes")).rejects.toThrow("no diagram")
})

it("typesets a mind map's formulas without fetching KaTeX", async () => {
  const { Transformer } = await loadMarkmap()
  expect(new Transformer().transform("# $x^2$").root.content).toContain('class="katex"')
})
