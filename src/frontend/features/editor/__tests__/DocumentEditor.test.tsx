import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { DocumentEditor } from "@/features/editor/DocumentEditor"
import type { CanvasEditorProps } from "@/features/editor/canvas/CanvasEditor"
import { SharedCanvas } from "@/features/editor/canvas/SharedCanvas"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { fileViewerRawUrl } from "@/lib/client"

const api = vi.hoisted(() => ({
  canvasEndpoint: (key: string) => key,
  loadFileViewerText: vi.fn(),
  readFileRootRendered: vi.fn(() => new Promise<string>(() => {})),
  writeDocument: vi.fn(),
  writeRootFile: vi.fn(),
  sharedCanvasEndpoint: (secret: string) => secret,
  loadCanvasSnapshot: vi.fn(),
  submitCanvasMutations: vi.fn(),
  ApiError: class ApiError extends Error {
    status: number
    constructor(message: string, status: number) {
      super(message)
      this.status = status
    }
  },
}))

vi.mock("@/lib/client/api", () => api)
vi.mock("@/hooks/useFollowFiles", () => ({ useFollowFiles: () => {} }))
vi.mock("@/lib/client/streams/changes", () => ({ syncCursorReady: () => Promise.resolve(), subscribeToChanges: () => () => {} }))
const collaboration = vi.hoisted(() => ({
  useCollaborativeCanvas: vi.fn(),
  replace: vi.fn(),
  retry: vi.fn(),
}))

vi.mock("@/features/editor/canvas/useCollaborativeCanvas", () => collaboration)
vi.mock("@/lib/client/streams/canvas", () => ({ subscribeToCanvasMutationBatches: () => () => {} }))
// Stands in for the canvas of a file on disk; `CollaborativeCanvasEditor` keeps the real canvas
vi.mock("@/features/editor/canvas/CanvasEditor", async (importOriginal) => ({
  ...await importOriginal<object>(),
  CanvasEditor: ({ doc, onChange }: CanvasEditorProps) => (
    <button type="button" data-testid="canvas" onClick={() => onChange({ ...doc, strokes: [] })}>
      {doc.strokes[0]?.points[0]?.[0] ?? "empty"}
    </button>
  ),
}))

/** A stored canvas holding one text note. */
function canvasWithNote(text: string) {
  return { version: 1, frames: [], strokes: [], attachments: [], texts: [{ id: "note-1", x: 0, y: 0, width: 200, height: 40, size: 16, color: "#000", text }] }
}
vi.mock("@/features/editor/AssistedConsoleEditor", () => ({
  AssistedConsoleEditor: ({ value, onChange, children }: { value: string; onChange: (next: string) => void; children: React.ReactNode }) => (
    <div><textarea aria-label="Document text" value={value} onChange={(e) => onChange(e.target.value)} />{children}</div>
  ),
}))
vi.mock("@/components/content/PlotElement", () => ({
  PlotElement: ({ figure }: { figure: unknown }) => <output data-testid="rendered-plot">{JSON.stringify(figure)}</output>,
}))
vi.mock("@/components/content/LaTeXMarkdown", () => ({
  LaTeXMarkdown: ({ content }: { content: string }) => <output data-testid="rendered-markdown">{content}</output>,
}))

describe("DocumentEditor canvas collaboration", () => {
  beforeEach(() => {
    collaboration.replace.mockReset()
    collaboration.retry.mockReset()
    collaboration.useCollaborativeCanvas.mockReturnValue({
      document: { version: 1, frames: [], strokes: [{ id: "stroke-1", points: [["remote"]], color: "#000", width: 2 }], attachments: [], texts: [] },
      replace: collaboration.replace,
      retry: collaboration.retry,
      status: "ready",
    })
  })

  it("saves a canvas on disk to its file when leaving it", async () => {
    const loaded = JSON.stringify({ version: 1, frames: [], strokes: [{ id: "s", points: [["root"]], color: "#000", width: 2 }], attachments: [], texts: [] })
    api.loadFileViewerText.mockResolvedValueOnce(loaded)
    api.writeRootFile.mockResolvedValue(undefined)
    const { unmount } = render(<DocumentEditor path="/notes/sketch.canvas" slug="" onClose={vi.fn()} />)

    expect(await screen.findByTestId("canvas")).toHaveTextContent("root")
    expect(collaboration.useCollaborativeCanvas).not.toHaveBeenCalledWith("/notes/sketch.canvas")

    fireEvent.click(screen.getByTestId("canvas"))
    unmount() // leaving flushes the pending autosave
    await waitFor(() => expect(api.writeRootFile).toHaveBeenCalledWith("/notes/sketch.canvas", expect.stringContaining("\"strokes\":[]"), loaded))
    expect(api.writeDocument).not.toHaveBeenCalled()
  })

  it("opens a canvas on disk as a file and autosaves it there", async () => {
    const loaded = JSON.stringify({ version: 1, frames: [], strokes: [{ id: "s", points: [["disk"]], color: "#000", width: 2 }], attachments: [], texts: [] })
    api.loadFileViewerText.mockResolvedValueOnce(loaded)
    api.writeRootFile.mockResolvedValue(undefined)
    collaboration.useCollaborativeCanvas.mockClear()
    render(<DocumentEditor path="/repo/board.canvas" slug="proj" onClose={() => {}} />)

    expect(await screen.findByTestId("canvas")).toHaveTextContent("disk")
    expect(collaboration.useCollaborativeCanvas).not.toHaveBeenCalled()

    vi.useFakeTimers()
    try {
      fireEvent.click(screen.getByTestId("canvas"))
      await vi.advanceTimersByTimeAsync(1000)
    } finally {
      vi.useRealTimers()
    }
    expect(api.writeRootFile).toHaveBeenCalledWith("/repo/board.canvas", expect.stringContaining("\"strokes\":[]"), loaded)
  })

  it("keeps a loaded canvas mounted when sync is transiently unavailable", async () => {
    collaboration.useCollaborativeCanvas.mockReturnValue({
      document: canvasWithNote("remote"),
      replace: collaboration.replace,
      retry: collaboration.retry,
      status: "error",
    })

    render(<DocumentEditor path="project/project/document/notes.canvas" slug="project" onClose={vi.fn()} />, { wrapper: UndoDeleteProvider })

    expect(await screen.findByText("remote")).toBeInTheDocument()
    expect(screen.getByText(/Canvas sync interrupted/)).toBeInTheDocument()
    fireEvent.click(screen.getByText("Retry"))
    expect(collaboration.retry).toHaveBeenCalledOnce()
  })

  it("tells on a shared canvas that the server refuses its edits", async () => {
    const { useCollaborativeCanvas } = await vi.importActual<typeof import("@/features/editor/canvas/useCollaborativeCanvas")>("@/features/editor/canvas/useCollaborativeCanvas")
    collaboration.useCollaborativeCanvas.mockImplementation(useCollaborativeCanvas)
    api.loadCanvasSnapshot.mockResolvedValue({ revision: 1, document: canvasWithNote("shared") })
    api.submitCanvasMutations.mockRejectedValue(new api.ApiError("Not found", 404))
    render(<SharedCanvas secret="link" />, { wrapper: UndoDeleteProvider })

    fireEvent.click(await screen.findByText("shared"))
    expect(screen.queryByRole("status")).not.toBeInTheDocument()
    fireEvent.change(screen.getByDisplayValue("shared"), { target: { value: "edited" } })

    expect(await screen.findByRole("status")).toHaveTextContent("Changes may not be saved")
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument()
    expect(screen.getByDisplayValue("edited")).toBeInTheDocument()
  })
})

describe("DocumentEditor tool artifacts", () => {
  it("renders plot JSON by default and switches between render and text", async () => {
    const figure = { data: [{ type: "bar", y: [1, 2] }] }
    api.loadFileViewerText.mockResolvedValueOnce(JSON.stringify(figure))
    render(<DocumentEditor path="project/proj/document/sandbox_plot-call-1.plot.json" slug="proj" onClose={vi.fn()} />)

    expect(await screen.findByTestId("rendered-plot")).toHaveTextContent(JSON.stringify(figure))
    fireEvent.click(screen.getByRole("button", { name: "Text" }))
    expect(screen.getByRole("textbox", { name: "Document text" })).toHaveValue(JSON.stringify(figure))
    fireEvent.click(screen.getByRole("button", { name: "Render" }))
    expect(screen.getByTestId("rendered-plot")).toBeInTheDocument()
  })

  it("renders a Plotly figure in any .json file, but not other JSON", async () => {
    const figure = { data: [{ type: "scatter", y: [1, 2] }], layout: { title: { text: "Loss" } } }
    api.loadFileViewerText.mockResolvedValueOnce(JSON.stringify(figure))
    const { unmount } = render(<DocumentEditor path="project/proj/document/gradient-descent.json" slug="proj" onClose={vi.fn()} />)
    expect(await screen.findByTestId("rendered-plot")).toHaveTextContent(JSON.stringify(figure))
    unmount()

    api.loadFileViewerText.mockResolvedValueOnce(JSON.stringify({ data: [1, 2], layout: {} }))
    render(<DocumentEditor path="project/proj/document/response.json" slug="proj" onClose={vi.fn()} />)
    expect(await screen.findByRole("textbox", { name: "Document text" })).toBeInTheDocument()
    expect(screen.queryByTestId("rendered-plot")).not.toBeInTheDocument()
  })

  it.each([
    { language: "markmap", file: "mindmap-call-1.md", text: "```markmap\n# Topic\n```", rendered: "```markmap # Topic ```" },
    { language: "mermaid", file: "diagram-call-1.md", text: "# Mermaid diagram\n\n```mermaid\nflowchart TD\n  A --> B\n```\n", rendered: "```mermaid" },
  ])("renders $language markdown by default", async ({ file, text, rendered }) => {
    api.loadFileViewerText.mockResolvedValueOnce(text)
    render(<DocumentEditor path={`project/proj/document/${file}`} slug="proj" onClose={vi.fn()} />)

    expect(await screen.findByTestId("rendered-markdown")).toHaveTextContent(rendered)
    expect(screen.getByRole("button", { name: "Text" })).toHaveAttribute("aria-pressed", "false")
  })
})

describe("DocumentEditor text files", () => {
  it("saves a file on disk in place on Ctrl+S", async () => {
    api.loadFileViewerText.mockResolvedValueOnce("# Notes")
    api.writeRootFile.mockClear().mockResolvedValue(undefined)
    render(<DocumentEditor path="/repo/notes.md" slug="proj" onClose={vi.fn()} />)

    await screen.findByRole("textbox", { name: "Document text" })
    fireEvent.keyDown(document, { key: "s", ctrlKey: true })
    await waitFor(() => expect(api.writeRootFile).toHaveBeenCalledWith("/repo/notes.md", "# Notes", "# Notes"))
    expect(api.writeDocument).not.toHaveBeenCalled()
  })
})

describe("DocumentEditor stored documents another device changed", () => {
  const key = "project/proj/document/notes.md"

  async function typeAndSave(text: string) {
    api.loadFileViewerText.mockResolvedValueOnce("one\ntwo")
    render(<DocumentEditor path={key} slug="proj" onClose={vi.fn()} />)
    const textbox = await screen.findByRole("textbox", { name: "Document text" })
    fireEvent.change(textbox, { target: { value: text } })
    fireEvent.keyDown(document, { key: "s", ctrlKey: true })
    return textbox
  }

  it("saves over the text the edit was made from and shows the merged text", async () => {
    api.writeDocument.mockReset().mockResolvedValue({ content: "theirs\nmine" })
    const textbox = await typeAndSave("one\nmine")

    await waitFor(() => expect(textbox).toHaveValue("theirs\nmine"))
    expect(api.writeDocument).toHaveBeenCalledWith("proj", "notes.md", "one\nmine", "one\ntwo")
  })

  it("keeps the typed text of a refused save and shows why", async () => {
    api.writeDocument.mockReset().mockRejectedValue(new api.ApiError("Not saved.", 409))
    api.loadFileViewerText.mockResolvedValue("theirs")
    const textbox = await typeAndSave("mine")

    expect(await screen.findByRole("alert")).toHaveTextContent("Not saved. Save again to replace it")
    expect(textbox).toHaveValue("mine")
  })
})

describe("DocumentEditor files without text", () => {
  it("shows an image from its raw URL, not in the editor", () => {
    api.loadFileViewerText.mockClear()
    render(<DocumentEditor path="/repo/paper/imgs/plot.PNG" slug="" onClose={vi.fn()} />)

    expect(screen.getByRole("img", { name: "plot.PNG" })).toHaveAttribute("src", fileViewerRawUrl("/repo/paper/imgs/plot.PNG"))
    expect(api.loadFileViewerText).not.toHaveBeenCalled()
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument()
  })

  it("keeps the message for a binary file that is not an image", async () => {
    api.loadFileViewerText.mockRejectedValueOnce(new api.ApiError("Not text", 415))
    render(<DocumentEditor path="/repo/paper/data.bin" slug="" onClose={vi.fn()} />)

    expect(await screen.findByText("This is not a text file, so it cannot be opened in the editor.")).toBeInTheDocument()
    expect(screen.queryByRole("img")).not.toBeInTheDocument()
  })
})
