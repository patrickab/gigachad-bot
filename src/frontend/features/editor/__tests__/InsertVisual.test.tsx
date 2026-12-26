// The picker of saved plots and diagrams: what it offers and what it hands to its host.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { fenceOf, InsertVisual, loadDiagram } from "../InsertVisual"

const documents = vi.hoisted(() => ({ project: [] as unknown[], global: [] as unknown[] }))
const loadFileViewerText = vi.hoisted(() => vi.fn())
vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client")>(), loadFileViewerText, projectDocumentsResource: () => "project", notesResource: "global",
}))
vi.mock("@/hooks/useResource", () => ({ useResource: (_label: null, resource: "project" | "global") => documents[resource] }))

const file = (path: string) => ({ path, name: path.split("/").pop() })
const MERMAID = "```mermaid\nflowchart LR\n  A --> B\n```"

beforeEach(() => {
  documents.project = [file("p/Sine.plot.json"), file("p/Flow.diagram.md"), file("p/notes.md")]
  documents.global = [file("note/Wave.plot.json")]
  loadFileViewerText.mockReset().mockResolvedValue(`# Mermaid diagram\n\n${MERMAID}\n`)
})

const open = () => fireEvent.click(screen.getByRole("button", { name: "Insert plot or diagram" }))

it("offers saved visuals of the project and global ones, no other documents", () => {
  render(<InsertVisual projectSlug="p" onPlot={vi.fn()} onDiagram={vi.fn()} onError={vi.fn()} />)
  open()
  expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual(["SinePlot", "FlowDiagram", "WavePlot"])
})

it("hands on plots and diagrams by their path", async () => {
  const onPlot = vi.fn(async () => {})
  const onDiagram = vi.fn(async () => {})
  render(<InsertVisual projectSlug="p" onPlot={onPlot} onDiagram={onDiagram} onError={vi.fn()} />)
  open()
  fireEvent.click(screen.getByText("Sine"))
  await waitFor(() => expect(onPlot).toHaveBeenCalledWith("p/Sine.plot.json"))
  open()
  fireEvent.click(screen.getByText("Flow"))
  await waitFor(() => expect(onDiagram).toHaveBeenCalledWith("p/Flow.diagram.md"))
})

it("loads a saved diagram as its fence", async () => {
  await expect(loadDiagram("p/Flow.diagram.md")).resolves.toBe(MERMAID)
})

it("reports a plot that could not be inserted", async () => {
  const onError = vi.fn()
  const failure = new Error("No Chrome")
  render(<InsertVisual projectSlug="p" onPlot={async () => { throw failure }} onDiagram={vi.fn()} onError={onError} />)
  open()
  fireEvent.click(screen.getByText("Sine"))
  await waitFor(() => expect(onError).toHaveBeenCalledWith(failure))
})

it("keeps a mind map's nested code fences", () => {
  const markmap = "````markmap\n# Root\n```js\n1\n```\n````"
  expect(fenceOf(`${markmap}\n`)).toBe(markmap)
})
