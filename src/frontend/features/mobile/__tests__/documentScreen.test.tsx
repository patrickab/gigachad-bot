// The phone's workbench document while its file changes: Markdown keeps the shown text until the new one is read, and a new
// PDF build reaches the mounted viewer. The backend's routes, its file watch and the pdf.js viewer are faked.
import { act, render, screen, waitFor } from "@testing-library/react"
import { useEffect } from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { announceFileChange } from "@/lib/client"
import type { LatexBuild, TexProject } from "@/lib/domain/latex"
import { DocumentScreen } from "../workbench/DocumentScreen"

const api = vi.hoisted(() => ({
  loadFileViewerText: vi.fn<(path: string) => Promise<string>>(),
  buildLatex: vi.fn<(root: string) => Promise<LatexBuild>>(),
  loadTexProject: vi.fn<(path: string) => Promise<TexProject>>(),
  prepareWorkbench: vi.fn(async (path: string) => ({ path })),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/lib/client/streams/fileWatch", async (importOriginal) => ({ ...await importOriginal<object>(), watchFiles: () => () => {} }))
vi.mock("@/lib/client/streams/changes", async (importOriginal) => ({ ...await importOriginal<object>(), subscribeToChanges: () => () => {} }))

vi.mock("next/navigation", () => ({ useRouter: () => ({}), usePathname: () => "/m/document" }))

const viewerMounted = vi.hoisted(() => vi.fn())
vi.mock("@/components/content/LazyPdfViewer", () => ({
  LazyPdfViewer: function FakePdfViewer({ url, documentKey }: { url: string; documentKey?: string }) {
    useEffect(() => { viewerMounted() }, [])
    return <div data-testid="pdf" data-key={documentKey}>{decodeURIComponent(url)}</div>
  },
}))

const NOTES = "/home/me/notes.md"
const FOLDER = "/home/me/thesis"
const ROOT = `${FOLDER}/main.tex`

const project = { folder: FOLDER, root: ROOT, candidates: [ROOT] } as TexProject
const buildOf = (pdfName: string) => ({ ok: true, pdf_path: `${FOLDER}/.latex-build/${pdfName}`, errors: [] }) as unknown as LatexBuild

beforeEach(() => vi.clearAllMocks())

describe("DocumentScreen while its document changes", () => {
  it("keeps the old Markdown shown until the new text arrived, in the same element", async () => {
    api.loadFileViewerText.mockResolvedValueOnce("old text")
    render(<DocumentScreen listedPath={NOTES} />)
    const article = (await screen.findByText("old text")).closest("article")

    const reread = Promise.withResolvers<string>()
    api.loadFileViewerText.mockReturnValueOnce(reread.promise)
    await act(async () => announceFileChange(NOTES))
    expect(api.loadFileViewerText).toHaveBeenCalledTimes(2)
    expect(screen.getByText("old text").closest("article")).toBe(article)

    await act(async () => reread.resolve("new text"))
    expect((await screen.findByText("new text")).closest("article")).toBe(article)
    expect(screen.queryByText("old text")).toBeNull()
  })

  it("keeps the old Markdown shown when reading the change fails", async () => {
    api.loadFileViewerText.mockResolvedValueOnce("old text")
    render(<DocumentScreen listedPath={NOTES} />)
    await screen.findByText("old text")

    api.loadFileViewerText.mockRejectedValueOnce(new Error("gone"))
    await act(async () => announceFileChange(NOTES))
    await screen.findByRole("alert")
    expect(screen.getByText("old text")).toBeTruthy()
  })

  it("hands a new PDF build to the mounted viewer as the same document", async () => {
    api.loadTexProject.mockResolvedValue(project)
    api.buildLatex.mockResolvedValueOnce(buildOf("out-a.pdf"))
    render(<DocumentScreen listedPath={ROOT} />)
    const viewer = await screen.findByTestId("pdf")
    expect(viewer.textContent).toContain("out-a.pdf")
    const documentKey = viewer.dataset.key

    api.buildLatex.mockResolvedValueOnce(buildOf("out-b.pdf"))
    await act(async () => announceFileChange(`${FOLDER}/chapter.tex`))
    await waitFor(() => expect(screen.getByTestId("pdf").textContent).toContain("out-b.pdf"))
    expect(viewerMounted).toHaveBeenCalledTimes(1)
    expect(screen.getByTestId("pdf").dataset.key).toBe(documentKey)
  })
})
