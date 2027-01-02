import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { useEffect } from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { announceFileChange, type OpenedWorkbenchChat } from "@/lib/client"
import type { FileTreeNode } from "@/lib/domain/files"
import type { LatexBuild, TexProject } from "@/lib/domain/latex"
import type { ThreadSummary } from "@/lib/domain/threads"
import { documentHref } from "../routes"
import { DocumentScreen } from "../workbench/DocumentScreen"

const api = vi.hoisted(() => ({
  loadFileViewerText: vi.fn<(path: string) => Promise<string>>(),
  buildLatex: vi.fn<(root: string) => Promise<LatexBuild>>(),
  loadTexProject: vi.fn<(path: string) => Promise<TexProject>>(),
  prepareWorkbench: vi.fn(async (path: string) => ({ path })),
  fileRootTree: vi.fn(async (): Promise<{ enabled: boolean; tree: FileTreeNode[] }> => ({ enabled: true, tree: [] })),
  openWorkbenchChat: vi.fn(),
  sendToThread: vi.fn<(threadId: string, text: string) => Promise<void>>(),
  fetchThread: vi.fn(),
  fetchThreadItems: vi.fn(async () => ({ items: [], earlier: null })),
  fetchThreadPending: vi.fn(async () => []),
  fetchThreadContextUsage: vi.fn(async () => null),
  fetchThreadUiParts: vi.fn(async () => []),
  fetchThreadToolStatus: vi.fn(async () => []),
}))
// The socket's end of a live thread: a subscription reads the thread at once
vi.mock("@/lib/client/streams/threadSocket", () => ({
  subscribeThread: (_threadId: string, subscriber: { onReload: () => void }) => {
    subscriber.onReload()
    return () => {}
  },
  observeThreadSocket: () => () => {},
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/lib/client/streams/fileWatch", async (importOriginal) => ({ ...await importOriginal<object>(), watchFiles: () => () => {} }))
vi.mock("@/lib/client/streams/changes", async (importOriginal) => ({ ...await importOriginal<object>(), subscribeToChanges: () => () => {} }))

const replace = vi.hoisted(() => vi.fn<(href: string) => void>())
vi.mock("next/navigation", () => ({ useRouter: () => ({ replace }), usePathname: () => "/m/document" }))

const viewerMounted = vi.hoisted(() => vi.fn())
const preloadPdfViewer = vi.hoisted(() => vi.fn())
vi.mock("@/components/content/LazyPdfViewer", () => ({
  preloadPdfViewer,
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

describe("DocumentScreen of a stored document", () => {
  it("puts the path the document moved to into the address, so a reload still finds it", async () => {
    api.prepareWorkbench.mockResolvedValueOnce({ path: NOTES })
    api.loadFileViewerText.mockResolvedValue("text")
    render(<DocumentScreen listedPath="documents/thesis/notes.md" />)
    await waitFor(() => expect(replace).toHaveBeenCalledWith(documentHref(NOTES)))
  })
})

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

describe("DocumentScreen ahead of the PDF", () => {
  it("asks for the PDF viewer while the build of a LaTeX document still runs", async () => {
    api.loadTexProject.mockResolvedValue(project)
    api.buildLatex.mockReturnValueOnce(new Promise(() => {}))
    render(<DocumentScreen listedPath={ROOT} />)
    await waitFor(() => expect(api.buildLatex).toHaveBeenCalled())
    expect(preloadPdfViewer).toHaveBeenCalled()
  })

  it("does not ask for the PDF viewer for a Markdown document", async () => {
    api.loadFileViewerText.mockResolvedValueOnce("notes")
    render(<DocumentScreen listedPath={NOTES} />)
    await screen.findByText("notes")
    expect(preloadPdfViewer).not.toHaveBeenCalled()
  })
})

describe("DocumentScreen's source picker", () => {
  const file = (path: string): FileTreeNode => ({ name: path.split("/").pop()!, path, type: "file" })
  const folder = (path: string, children: FileTreeNode[]): FileTreeNode => ({ name: path.split("/").pop()!, path, type: "folder", children })

  it("lists the LaTeX files of the project's folder and its subfolders, sorted, and no file outside it", async () => {
    const chapters = folder(`${FOLDER}/chapters`, [file(`${FOLDER}/chapters/ch10.tex`), file(`${FOLDER}/chapters/ch2.tex`)])
    const thesis = folder(FOLDER, [chapters, file(ROOT), file(`${FOLDER}/refs.bib`), file(`${FOLDER}/figure.png`)])
    const home: FileTreeNode = { name: "me", path: "/home/me", type: "root", children: [thesis, file("/home/me/other.tex")] }
    // The folder is mounted itself too, so the tree holds its root file twice
    const mountedFolder: FileTreeNode = { name: "thesis", path: FOLDER, type: "root", children: [file(ROOT)] }
    api.fileRootTree.mockResolvedValue({ enabled: true, tree: [home, mountedFolder] })
    api.loadTexProject.mockResolvedValue(project)
    api.buildLatex.mockResolvedValue(buildOf("out.pdf"))
    api.loadFileViewerText.mockResolvedValue("text")
    render(<DocumentScreen listedPath={ROOT} />)
    await screen.findByTestId("pdf")

    fireEvent.click(screen.getByRole("button", { name: "Source" }))
    fireEvent.click(await screen.findByRole("button", { name: "Source file" }))

    const offered = screen.getAllByRole("button", { name: /\.(tex|bib|png)$/ }).map((row) => row.textContent)
    expect(offered).toEqual(["chapters/ch2.tex", "chapters/ch10.tex", "main.tex", "refs.bib"])
    expect(api.fileRootTree).toHaveBeenCalledWith({ whole: [FOLDER] })
  })
})

describe("DocumentScreen's chat", () => {
  it("sends the lead with the first message only, and owes it again when that send failed", async () => {
    api.loadFileViewerText.mockResolvedValue("text")
    const thread = { threadId: "t1", cwd: "/home/me" } as ThreadSummary
    const chat: OpenedWorkbenchChat = {
      thread, link: { active: "t1", sessionIds: ["t1"], moved: [] }, kind: "markdown", cwd: "/home/me", pdfText: null, templates: null,
    }
    api.openWorkbenchChat.mockResolvedValue(chat)
    api.fetchThread.mockResolvedValue(thread)
    api.sendToThread.mockRejectedValueOnce(new Error("Send refused")).mockResolvedValue()
    render(<DocumentScreen listedPath={NOTES} />)
    fireEvent.click(await screen.findByRole("button", { name: "Open chat" }))
    const message = await screen.findByRole("textbox", { name: "Message" })
    await waitFor(() => expect(message).toBeEnabled())
    const send = async (text?: string) => {
      if (text) fireEvent.change(message, { target: { value: text } })
      await act(async () => fireEvent.click(screen.getByRole("button", { name: "Send" })))
    }

    await send("Fix it")
    await screen.findByText("Send refused")
    await send()
    await send("And the end")

    const sentTexts = api.sendToThread.mock.calls.map(([, text]) => text)
    expect(sentTexts).toEqual(["File: notes.md\n\nFix it", "File: notes.md\n\nFix it", "And the end"])
  })
})
