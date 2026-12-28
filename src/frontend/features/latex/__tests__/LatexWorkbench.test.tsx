// The LaTeX workbench around a faked editor and PDF pane: root choice, builds, SyncTeX both ways, slides, download, presenting.
import type { ComponentProps } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { WorkbenchEditorActions, WorkbenchProps } from "@/features/workbench/Workbench"
import type { PdfReveal } from "@/components/content/PdfViewer"
import type { PdfWord } from "@/components/content/pdf/pdfText"
import type { LatexBuild, LatexPrimitive, LatexTemplates, SynctexClickedSource, SynctexSource, SynctexView, TexProject } from "@/lib/domain/latex"

const api = vi.hoisted(() => ({
  ApiError: class ApiError extends Error { status = 500 },
  buildLatex: vi.fn<(path: string) => Promise<LatexBuild>>(),
  loadTexProject: vi.fn<(path: string) => Promise<TexProject>>(),
  chooseTexRoot: vi.fn<(path: string, root: string) => Promise<TexProject>>(),
  loadLatexTemplates: vi.fn<(root: string) => Promise<LatexTemplates>>(async () => ({ theme: null, primitives: [] })),
  findSynctexSource: vi.fn<(root: string, page: number, x: number, y: number, word?: string, offset?: number, occurrence?: number) => Promise<SynctexClickedSource>>(),
  findSynctexView: vi.fn<(root: string, file: string, line: number) => Promise<SynctexView>>(),
  findSlideEnd: vi.fn<(root: string, page: number) => Promise<SynctexSource>>(),
}))
vi.mock("@/lib/client/api", () => api)
const follow = vi.hoisted(() => ({ folders: [] as readonly string[], changed: null as ((path: string) => void) | null }))
vi.mock("@/hooks/useFollowFiles", () => ({
  useFollowFiles: (_files: readonly string[], onChange: (path: string) => void, folders: readonly string[] = []) => {
    follow.folders = folders
    follow.changed = onChange
  },
}))
const workbench = vi.hoisted(() => ({
  props: null as WorkbenchProps | null,
  send: vi.fn<WorkbenchEditorActions["send"]>(() => true),
  reveal: vi.fn<WorkbenchEditorActions["reveal"]>(),
  focus: vi.fn(),
}))
// The workbench shows its pane, its status with the notice and its `center` controls
vi.mock("@/features/workbench/Workbench", () => ({
  Workbench: (props: WorkbenchProps) => {
    workbench.props = props
    const editor: WorkbenchEditorActions = { reveal: workbench.reveal, send: workbench.send, focus: workbench.focus }
    return <div data-testid="workbench">
      {props.renderPane({ layout: { width: 600, top: 56, bottom: 12, height: 500 }, text: null, unsaved: null, editUnsaved: () => false, loadError: null, showPassage: () => {}, saveUnsaved: async () => {}, comments: { recipient: "document:/p", submit: async () => true, renderAsk: () => null }, refresh: async () => {}, editor })}
      {props.status}
      {props.notices?.notice && <span role="alert">{props.notices.notice}</span>}
      {props.center?.(editor)}
    </div>
  },
}))
// The PDF viewer is out of scope, the pane shows what it would say instead of a PDF, hands out its double-click and slide gap and notes the spot it reveals
type PageDoubleClick = (page: number, x: number, y: number, word: PdfWord) => void
type SlideGap = { marked: number | null; onChoose: (page: number) => void; onClear: () => void }
const NO_WORD: PdfWord = { text: "", offset: 0, occurrence: 0 }
const pdf = vi.hoisted(() => ({ doubleClick: null as PageDoubleClick | null, reveal: undefined as PdfReveal | undefined, slideGap: undefined as SlideGap | undefined }))
vi.mock("../LatexPdfPane", () => ({
  LatexPdfPane: ({ emptyMessage, onPageDoubleClick, reveal, slideGap }: { emptyMessage: string | null; onPageDoubleClick?: PageDoubleClick; reveal?: PdfReveal; slideGap?: SlideGap }) => {
    pdf.doubleClick = onPageDoubleClick ?? null
    pdf.reveal = reveal
    pdf.slideGap = slideGap
    return emptyMessage ?? "pdf"
  },
}))

import { LatexWorkbench } from "../LatexWorkbench"

type WorkbenchOwnProps = ComponentProps<typeof LatexWorkbench>

const FOLDER = "/home/me/thesis"
const ROOT = `${FOLDER}/main.tex`
const CHAPTER = `${FOLDER}/chapters/intro.tex`
const built = { ok: true, pdf_path: `${FOLDER}/.latex-build/main.pdf`, duration_ms: 100, errors: [], log_tail: "" } as unknown as LatexBuild

/** The workbench of the file at `path`, the parts of its props the tests do not read left out. */
const workbenchOf = (path: string, props: Partial<WorkbenchOwnProps> = {}) =>
  <LatexWorkbench {...{ path, onTexFolder: vi.fn(), ...props } as unknown as WorkbenchOwnProps} />

const primitive = (name: string, label: string, summary: string): LatexPrimitive =>
  ({ id: `text/${name}`, group: "text", group_label: "Text", label, description: `${summary}, in full`, summary, text: `\\begin{frame}{${label}}\n\\end{frame}\n`, preview: 7 })
const PRESENTATION: LatexTemplates = {
  theme: "presentation",
  primitives: [
    primitive("title", "Title", "Title slide"),
    primitive("bullets", "Bullets", "Cause and effect points"),
  ],
}

/** What `send` gets for inserting the slide `text`. */
const insertOf = (text: string) => [{ type: "insert_frame", text }, "Neovim is not ready, the slide was not added"] as const

/** The workbench of a presentation root with its "Add slide" list open. */
async function openSlideList() {
  api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: ROOT, candidates: [] })
  api.buildLatex.mockResolvedValue(built)
  api.loadLatexTemplates.mockResolvedValueOnce(PRESENTATION)
  render(workbenchOf(ROOT))
  fireEvent.click(await screen.findByRole("button", { name: "Add slide" }))
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  workbench.props = null
  pdf.doubleClick = null
  pdf.reveal = undefined
  pdf.slideGap = undefined
})

describe("LatexWorkbench", () => {
  it("builds the project's root, not the open file, and again for every change in the project folder", async () => {
    api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: ROOT, candidates: [] })
    api.buildLatex.mockResolvedValue(built)
    render(workbenchOf(CHAPTER))
    await waitFor(() => expect(api.buildLatex).toHaveBeenCalledTimes(1))
    expect(api.buildLatex).toHaveBeenLastCalledWith(ROOT)
    expect(follow.folders).toEqual([FOLDER])

    act(() => follow.changed?.(`${FOLDER}/refs.bib`))
    await waitFor(() => expect(api.buildLatex).toHaveBeenCalledTimes(2))
    expect(api.buildLatex).toHaveBeenLastCalledWith(ROOT)
  })

  it("reports the project folder for the tab to remember, once per folder", async () => {
    const onTexFolder = vi.fn()
    api.loadTexProject.mockImplementation(async (path) => {
      const folder = path.startsWith(FOLDER) ? FOLDER : "/home/me/talk"
      return { folder, root: `${folder}/main.tex`, candidates: [] }
    })
    api.buildLatex.mockResolvedValue(built)
    const view = render(workbenchOf(CHAPTER, { onTexFolder }))
    await waitFor(() => expect(onTexFolder).toHaveBeenCalledExactlyOnceWith(FOLDER))

    view.rerender(workbenchOf(ROOT, { onTexFolder, texFolder: FOLDER }))
    await waitFor(() => expect(api.loadTexProject).toHaveBeenLastCalledWith(ROOT))
    view.rerender(workbenchOf("/home/me/talk/main.tex", { onTexFolder, texFolder: FOLDER }))
    await waitFor(() => expect(onTexFolder.mock.calls).toEqual([[FOLDER], ["/home/me/talk"]]))
  })

  it("lets the user choose the root of a file without one, writes the choice and builds it", async () => {
    const orphan = `${FOLDER}/notes.tex`
    api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: null, candidates: [ROOT, `${FOLDER}/book.tex`] })
    api.chooseTexRoot.mockResolvedValue({ folder: FOLDER, root: ROOT, candidates: [] })
    api.buildLatex.mockResolvedValue(built)
    render(workbenchOf(orphan))

    fireEvent.click(await screen.findByRole("button", { name: "main.tex" }))
    await waitFor(() => expect(api.buildLatex).toHaveBeenCalledExactlyOnceWith(ROOT))
    expect(api.chooseTexRoot).toHaveBeenCalledExactlyOnceWith(orphan, ROOT)
    expect(screen.queryByRole("button", { name: "main.tex" })).not.toBeInTheDocument()
  })

  it("keeps the picker and says why when the choice could not be written", async () => {
    api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: null, candidates: [ROOT] })
    api.chooseTexRoot.mockRejectedValue(new Error("Not a root"))
    render(workbenchOf(`${FOLDER}/notes.tex`))

    fireEvent.click(await screen.findByRole("button", { name: "main.tex" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Not a root")
    await waitFor(() => expect(screen.getByRole("button", { name: "main.tex" })).toBeEnabled())
    expect(api.buildLatex).not.toHaveBeenCalled()
  })

  it.each([
    { candidates: [ROOT], expected: () => screen.findByRole("button", { name: "main.tex" }) },
    { candidates: [], expected: () => screen.findByText("No root document") },
  ])("offers the candidates of a file without root, or says there is none ($candidates)", async ({ candidates, expected }) => {
    api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: null, candidates })
    render(workbenchOf(`${FOLDER}/refs.bib`))
    expect(await expected()).toBeInTheDocument()
    expect(api.buildLatex).not.toHaveBeenCalled()
  })

  it("offers a retry when the project cannot be read", async () => {
    api.loadTexProject.mockRejectedValueOnce(new Error("Outside the roots"))
    api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: ROOT, candidates: [] })
    api.buildLatex.mockResolvedValue(built)
    render(workbenchOf(ROOT))

    fireEvent.click(await screen.findByRole("button", { name: "Retry" }))
    await waitFor(() => expect(api.buildLatex).toHaveBeenCalledExactlyOnceWith(ROOT))
    expect(screen.getByTestId("workbench")).toBeInTheDocument()
  })

  it("says why the slide templates of the root could not be read", async () => {
    api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: ROOT, candidates: [] })
    api.buildLatex.mockResolvedValue(built)
    api.loadLatexTemplates.mockRejectedValueOnce(new Error("Theme unreadable"))
    render(workbenchOf(ROOT))

    expect(await screen.findByRole("alert")).toHaveTextContent("Theme unreadable")
  })

  // Keys, focus, filtering mechanics and Escape belong to CommandPicker's tests, these prove AddSlide's wiring
  it("inserts the picked slide's text into Neovim and closes", async () => {
    await openSlideList()
    const search = screen.getByRole("combobox", { name: "Search slides…" })

    fireEvent.keyDown(search, { key: "ArrowDown" })
    fireEvent.keyDown(search, { key: "Enter" })

    expect(workbench.send).toHaveBeenCalledExactlyOnceWith(...insertOf(PRESENTATION.primitives[1].text))
    expect(workbench.focus).toHaveBeenCalledOnce()
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Slide primitives" })).not.toBeInTheDocument())
  })
})

describe("LatexWorkbench inverse search", () => {
  /** The workbench of `CHAPTER` with its PDF on screen. */
  async function showPdf() {
    api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: ROOT, candidates: [] })
    api.buildLatex.mockResolvedValue(built)
    render(workbenchOf(CHAPTER))
    await waitFor(() => expect(pdf.doubleClick).not.toBeNull())
  }

  it.each([
    { file: "the shown file", source: CHAPTER },
    { file: "another project file", source: ROOT },
  ])("reveals the source line and column SyncTeX finds for a double-clicked spot and word in $file", async ({ source }) => {
    api.findSynctexSource.mockResolvedValue({ path: source, line: 42, column: 9 })
    await showPdf()

    act(() => pdf.doubleClick?.(2, 72.5, 144, { text: "the", offset: 1, occurrence: 2 }))

    await waitFor(() => expect(workbench.reveal).toHaveBeenCalledExactlyOnceWith(source, 42, 9, { focus: true }))
    expect(api.findSynctexSource).toHaveBeenCalledExactlyOnceWith(ROOT, 2, 72.5, 144, "the", 1, 2)
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it("says so when SyncTeX knows no source line for the spot, and clears it once a spot has one", async () => {
    api.findSynctexSource.mockRejectedValueOnce(Object.assign(new api.ApiError("No match"), { status: 404 }))
    await showPdf()

    act(() => pdf.doubleClick?.(1, 10, 10, NO_WORD))

    expect(await screen.findByRole("alert")).toHaveTextContent("No source line for this spot")
    expect(workbench.reveal).not.toHaveBeenCalled()

    api.findSynctexSource.mockResolvedValueOnce({ path: ROOT, line: 3, column: 0 })
    act(() => pdf.doubleClick?.(1, 300, 400, NO_WORD))
    await waitFor(() => expect(workbench.reveal).toHaveBeenCalledExactlyOnceWith(ROOT, 3, 0, { focus: true }))
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })
})

describe("LatexWorkbench forward search", () => {
  /** The workbench of `CHAPTER` with its PDF on screen. */
  async function showPdf() {
    api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: ROOT, candidates: [] })
    api.buildLatex.mockResolvedValue(built)
    render(workbenchOf(CHAPTER))
    await waitFor(() => expect(pdf.doubleClick).not.toBeNull())
  }

  /** `<leader>v` on 1-based `line` of `CHAPTER`, resolving whether the PDF moved to its spot. */
  async function forwardSearch(line: number) {
    let moved: boolean | undefined
    await act(async () => { moved = await workbench.props?.onForwardSearch?.(CHAPTER, line) })
    return moved
  }

  it("reveals the PDF spot and the line's words SyncTeX finds for the line and answers that the PDF moved, again for the same line", async () => {
    api.findSynctexView.mockResolvedValue({ page: 3, x: 72, y: 200, words: ["Growth", "doubled"] })
    await showPdf()

    expect(await forwardSearch(12)).toBe(true)

    expect(pdf.reveal).toMatchObject({ page: 3, y: 200, words: ["Growth", "doubled"] })
    expect(api.findSynctexView).toHaveBeenCalledExactlyOnceWith(ROOT, CHAPTER, 12)
    const firstKey = pdf.reveal?.key

    expect(await forwardSearch(12)).toBe(true)
    expect(pdf.reveal?.key).not.toBe(firstKey)
    expect(pdf.reveal).toMatchObject({ page: 3, y: 200 })
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it.each([404, 403])("says so when SyncTeX has no PDF spot for the line (%i) and answers that the PDF stayed", async (status) => {
    api.findSynctexView.mockRejectedValueOnce(Object.assign(new api.ApiError("No match"), { status }))
    await showPdf()

    expect(await forwardSearch(12)).toBe(false)

    expect(await screen.findByRole("alert")).toHaveTextContent("No PDF spot for this line")
    expect(pdf.reveal).toBeUndefined()
  })
})

describe("LatexWorkbench PDF download", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it("saves the built PDF under the root's name", async () => {
    const saved: string[] = []
    const fetchPdf = vi.fn<(url: string) => Promise<Response>>(async () => new Response(new Blob(["%PDF"])))
    vi.stubGlobal("fetch", fetchPdf)
    vi.stubGlobal("URL", class extends URL {
      static createObjectURL = () => "blob:pdf"
      static revokeObjectURL = () => {}
    })
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) { saved.push(this.download) })
    api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: ROOT, candidates: [] })
    api.buildLatex.mockResolvedValue(built)
    render(workbenchOf(CHAPTER))

    const button = await screen.findByRole("button", { name: "Download PDF" })
    await waitFor(() => expect(button).toBeEnabled())
    fireEvent.click(button)

    await waitFor(() => expect(saved).toEqual(["main.pdf"]))
    expect(fetchPdf.mock.calls[0][0]).toContain(encodeURIComponent(`${FOLDER}/.latex-build/main.pdf`))
  })
})

describe("LatexWorkbench presentation", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("opens the presenter window of the built PDF from the top bar of a project with a root", async () => {
    const open = vi.spyOn(window, "open").mockReturnValue({} as Window)
    api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: ROOT, candidates: [] })
    api.buildLatex.mockResolvedValue(built)
    render(workbenchOf(CHAPTER))

    const button = await screen.findByRole("button", { name: "Present" })
    await waitFor(() => expect(button).toBeEnabled())
    fireEvent.click(button)

    expect(open).toHaveBeenCalledTimes(1)
    const query = new URL(String(open.mock.calls[0][0]), window.location.origin).searchParams
    expect(query.get("role")).toBe("presenter")
    expect(query.get("pdf")).toContain(encodeURIComponent(`${FOLDER}/.latex-build/main.pdf`))
  })
})

describe("LatexWorkbench slide gap", () => {
  /** The workbench of a presentation root with its PDF on screen. */
  async function showPresentation() {
    api.loadTexProject.mockResolvedValue({ folder: FOLDER, root: ROOT, candidates: [] })
    api.buildLatex.mockResolvedValue(built)
    api.loadLatexTemplates.mockResolvedValueOnce(PRESENTATION)
    render(workbenchOf(ROOT))
    await waitFor(() => expect(pdf.slideGap).toBeDefined())
  }

  /** Picks the "Title" slide from the "Add slide" list. */
  function addTitleSlide() {
    fireEvent.click(screen.getByRole("button", { name: "Add slide" }))
    fireEvent.click(screen.getByRole("option", { name: /^Title/ }))
  }

  it("puts Neovim's cursor after the slide above a clicked gap and marks the gap until a slide is inserted", async () => {
    api.findSlideEnd.mockResolvedValue({ path: CHAPTER, line: 24 })
    await showPresentation()

    act(() => pdf.slideGap?.onChoose(3))

    await waitFor(() => expect(pdf.slideGap?.marked).toBe(3))
    expect(api.findSlideEnd).toHaveBeenCalledExactlyOnceWith(ROOT, 3)
    expect(workbench.reveal).toHaveBeenCalledExactlyOnceWith(CHAPTER, 24)

    addTitleSlide()

    expect(workbench.send).toHaveBeenCalledExactlyOnceWith(...insertOf(PRESENTATION.primitives[0].text))
    await waitFor(() => expect(pdf.slideGap?.marked).toBeNull())
  })
})
