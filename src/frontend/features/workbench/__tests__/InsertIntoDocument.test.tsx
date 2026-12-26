/** A saved plot or diagram goes into the document it was picked for, never into one opened while its image was drawn. */
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { InsertIntoDocument } from "../InsertIntoDocument"

const storePlotImage = vi.hoisted(() => vi.fn())
const storeDiagramImage = vi.hoisted(() => vi.fn())
const FENCE = "```mermaid\nflowchart LR\n  A --> B\n```"
vi.mock("@/features/editor/clipboardPaste", () => ({ storePlotImage, storeDiagramImage }))
vi.mock("@/features/editor/InsertVisual", async (importOriginal) => ({ ...await importOriginal<object>(), loadDiagram: async () => FENCE }))
vi.mock("@/lib/client/api/documents", async (importOriginal) => ({
  ...await importOriginal<object>(),
  listAllDocuments: vi.fn(async () => [
    { path: "project/p/document/Sine.plot.json", name: "Sine.plot.json" },
    { path: "project/p/document/Flow.diagram.md", name: "Flow.diagram.md" },
  ]),
  listNotes: vi.fn(async () => []),
}))

const stored = { placeholder_path: "imgs/sine-1.pdf", reference: "\\includegraphics{imgs/sine-1.pdf}" }
const editor = { reveal: vi.fn(), send: vi.fn(() => true), focus: vi.fn() }
const onNotice = vi.fn()
const insertInto = (path: string) => <InsertIntoDocument path={path} projectSlug={null} editor={editor} onNotice={onNotice} />

beforeEach(() => { vi.clearAllMocks() })

async function pickPlot() {
  let arrive = (_image: typeof stored) => {}
  storePlotImage.mockImplementationOnce(() => new Promise((resolve) => { arrive = resolve }))
  const view = render(insertInto("/p/a.tex"))
  fireEvent.click(screen.getByRole("button", { name: "Insert plot or diagram" }))
  fireEvent.click(await screen.findByText("Sine"))
  await waitFor(() => expect(storePlotImage).toHaveBeenCalledWith("/p/a.tex", "project/p/document/Sine.plot.json"))
  return { view, arrive: () => act(async () => arrive(stored)) }
}

it("inserts the plot's reference", async () => {
  const { arrive } = await pickPlot()
  await arrive()
  expect(editor.send).toHaveBeenCalledWith({ type: "insert_image", path: stored.placeholder_path, reference: stored.reference }, expect.any(String))
})

it("inserts nothing and says so once another document is shown", async () => {
  const { view, arrive } = await pickPlot()
  view.rerender(insertInto("/p/b.tex"))
  await arrive()
  expect(editor.send).not.toHaveBeenCalled()
  expect(onNotice).toHaveBeenCalledWith("insert", expect.stringContaining("nothing was inserted"))
})

async function pickDiagram(path: string) {
  render(insertInto(path))
  fireEvent.click(screen.getByRole("button", { name: "Insert plot or diagram" }))
  fireEvent.click(await screen.findByText("Flow"))
  await waitFor(() => expect(editor.send).toHaveBeenCalled())
}

it("inserts a diagram into LaTeX as an image and into Markdown as its text", async () => {
  storeDiagramImage.mockResolvedValue(stored)
  await pickDiagram("/p/a.tex")
  expect(storeDiagramImage).toHaveBeenCalledWith("/p/a.tex", "Flow", FENCE)
  expect(editor.send).toHaveBeenCalledWith({ type: "insert_image", path: stored.placeholder_path, reference: stored.reference }, expect.any(String))
  cleanup()
  editor.send.mockClear()
  await pickDiagram("/p/a.md")
  expect(editor.send).toHaveBeenCalledWith({ type: "insert_lines", text: FENCE }, expect.any(String))
  expect(storeDiagramImage).toHaveBeenCalledTimes(1)
})
