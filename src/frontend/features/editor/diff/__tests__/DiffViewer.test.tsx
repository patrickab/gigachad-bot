// The diff view of a checkout, from its files and patches to notes and editing; the API, Neovim and the file watch are faked.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, waitFor, within } from "@testing-library/react"
import { sidebarTakeover, useOffersSidebar } from "@/components/ui/SidebarTakeover"
import { saveOpenDocument } from "@/features/editor/openDocuments"
import { DiffViewer } from "@/features/editor/diff/DiffViewer"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { announceFileMove } from "@/lib/client"

const api = vi.hoisted(() => ({
  fetchRootDiffFiles: vi.fn<typeof import("@/lib/client/api").fetchRootDiffFiles>(),
  fetchRootFileDiff: vi.fn<typeof import("@/lib/client/api").fetchRootFileDiff>(),
  fetchRootDiffContent: vi.fn<typeof import("@/lib/client/api").fetchRootDiffContent>(),
  writeRootFile: vi.fn(),
  loadFileViewerText: vi.fn<typeof import("@/lib/client/api").loadFileViewerText>(),
}))
vi.mock("@/lib/client/api", () => api)
vi.mock("@/lib/client/streams/fileWatch", () => ({ watchCheckouts: () => () => {} }))
const neovim = vi.hoisted(() => ({ enabled: false, setContent: vi.fn(), saveUnsaved: vi.fn(async (_path: string) => {}), document: null as { content: string } | null, save: async (_text: string, _path: string, _base: string): Promise<string> => "" }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => neovim }))
vi.mock("@/features/editor/NeovimEditor", () => ({
  NeovimEditor: () => <div>neovim</div>,
  useNeovimTerminal: (document: { content: string } | null, save: (text: string, path: string, base: string) => Promise<string>) => {
    neovim.document = document
    neovim.save = save
    return { unsaved: new Map(), saveUnsaved: neovim.saveUnsaved, terminal: null, status: "ready", restart: () => {}, send: (command: { type: string; content?: string; path?: string }) => command.type === "set_content" && neovim.setContent(command.content, command.path) }
  },
}))
// The real tree, counting its renders.
const tree = vi.hoisted(() => ({ renders: 0 }))
vi.mock("@/components/ui/file-tree/FileTree", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/components/ui/file-tree/FileTree")>()
  return { ...original, FileTree: (props: Parameters<typeof original.FileTree>[0]) => { tree.renders++; return original.FileTree(props) } }
})
// The follow primitive is faked: a test reports a change of a file by calling what the editor registered.
const follow = vi.hoisted(() => ({ files: [] as readonly string[], onChange: (() => {}) as (path: string) => void }))
vi.mock("@/hooks/useFollowFiles", () => ({
  useFollowFiles: (files: readonly string[], onChange: (path: string) => void) => {
    follow.files = files
    follow.onChange = onChange
  },
}))

const PATCH = ["diff --git a/a.txt b/a.txt", "--- a/a.txt", "+++ b/a.txt", "@@ -1,2 +1,2 @@", " keep", "-old", "+new"].join("\n")

function selectCode(start: HTMLElement, end = start, startOffset = 0, endOffset = end.textContent!.length) {
  const range = document.createRange()
  range.setStart(start.firstChild!, startOffset)
  range.setEnd(end.firstChild!, endOffset)
  const selection = window.getSelection()!
  selection.removeAllRanges()
  selection.addRange(range)
  fireEvent(document, new Event("selectionchange"))
  fireEvent.pointerUp(start.closest('[aria-label="Diff"]')!)
}

async function openComment(view: ReturnType<typeof render>, text = "new") {
  selectCode(await within(view.getByLabelText("Diff")).findByText(text))
  fireEvent.click(view.getByRole("button", { name: "Comment on selection" }))
}

beforeEach(() => {
  neovim.enabled = false
  neovim.setContent.mockReset()
  neovim.saveUnsaved.mockClear()
  follow.files = []
  api.fetchRootDiffFiles.mockReset().mockResolvedValue({ is_git_repository: true, files: [{ path: "a.txt", status: "modified", stamp: "1", added: 1, removed: 1 }, { path: "dir/b.png", status: "added", stamp: "1", added: null, removed: null }] })
  api.fetchRootFileDiff.mockReset().mockImplementation(async (_root, path) => path === "a.txt" ? { supported: true, status: "modified", patch: PATCH } : { supported: false })
  api.fetchRootDiffContent.mockReset().mockReturnValue(new Promise(() => {}))
})
afterEach(() => { window.getSelection()?.removeAllRanges() })

describe("DiffViewer", () => {
  it("sends its own comments to the reviewer and then drops them, apart from those of another diff of the checkout", async () => {
    const note = (id: string, comment: string) => JSON.stringify([{ id, path: "a.txt", side: "new", line: 2, lineText: "new", quote: ["+new"], comment }])
    localStorage.setItem("diff-review:/repo", note("1", "Of the project"))
    localStorage.setItem("diff-review:session", note("2", "Of the session"))
    const send = vi.fn(async (_text: string) => {})
    const view = render(<DiffViewer root="/repo" id="session" reviewer={{ canSend: true, send }} onClose={() => {}} />)
    await within(view.getByLabelText("Diff")).findByText("new")

    fireEvent.click(view.getByRole("button", { name: /Send review/ }))
    await waitFor(() => expect(localStorage.getItem("diff-review:session")).toBeNull())
    expect(send).toHaveBeenCalledOnce()
    expect(send.mock.calls[0][0]).toContain("Of the session")
    expect(send.mock.calls[0][0]).not.toContain("Of the project")
    expect(localStorage.getItem("diff-review:/repo")).toContain("Of the project")
    localStorage.clear()
  })

  it("saves the edited file before it is left, and says so when that failed", async () => {
    neovim.enabled = true
    api.fetchRootDiffContent.mockResolvedValue({ base_content: "old", content: "new" })
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    expect(await saveOpenDocument("/repo")).toBe(true)
    expect(neovim.saveUnsaved).not.toHaveBeenCalled()

    fireEvent.click(within(await view.findByLabelText("Diff for a.txt")).getByRole("button", { name: "Edit diff" }))
    await view.findByText("neovim")
    neovim.saveUnsaved.mockRejectedValueOnce(new Error("disk full"))
    await act(async () => { expect(await saveOpenDocument("/repo")).toBe(false) })
    expect(neovim.saveUnsaved).toHaveBeenCalledWith("/repo/a.txt")
    expect(view.getByText("disk full")).toBeVisible()
    await act(async () => { expect(await saveOpenDocument("/repo")).toBe(true) })
  })

  it("closes with the sidebar on its files, but not while a file is edited", async () => {
    neovim.enabled = true
    api.fetchRootDiffContent.mockResolvedValue({ base_content: "old", content: "new" })
    const Sidebar = () => { useOffersSidebar(); return null }
    const onClose = vi.fn()
    const view = render(<><Sidebar /><DiffViewer root="/repo" onClose={onClose} /></>)
    const shutSidebar = () => act(() => sidebarTakeover.get()!.show({ isOpen: false }))
    const diff = within(await view.findByLabelText("Diff for a.txt"))
    shutSidebar()
    expect(onClose).toHaveBeenCalledOnce()

    fireEvent.click(diff.getByRole("button", { name: "Edit diff" }))
    await view.findByText("neovim")
    shutSidebar()
    expect(onClose).toHaveBeenCalledOnce()
    expect(sidebarTakeover.get()!.isOpen).toBe(false)
    expect(view.getByText("neovim")).toBeVisible()
  })

  it("does not report pending notes as gone from the diff of an unreadable folder", async () => {
    localStorage.setItem("diff-review:/repo", JSON.stringify([{ id: "1", path: "a.txt", side: "additions", line: 2, comment: "Rename this" }]))
    api.fetchRootDiffFiles.mockRejectedValue(new Error("gone"))
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)

    await view.findByText("Could not read this directory")
    expect(view.queryByText(/no longer in diff/)).toBeNull()
  })

  it("reads git once when its tab comes to the front, not before", async () => {
    vi.useFakeTimers()
    try {
      const inTab = (isActive: boolean) => <TabContext.Provider value={{ isActive, tab: { id: "diff" } } as TabContextValue}><DiffViewer root="/repo" onClose={() => {}} /></TabContext.Provider>
      const view = render(inTab(false))
      await act(async () => { await vi.advanceTimersByTimeAsync(10_000) })
      expect(api.fetchRootDiffFiles).toHaveBeenCalledTimes(0)

      view.rerender(inTab(true))
      await act(async () => { await vi.advanceTimersByTimeAsync(10_000) })
      expect(api.fetchRootDiffFiles).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it("renders every file together, including files without a text diff", async () => {
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    const diff = within(view.getByLabelText("Diff"))
    expect(await diff.findByText("old")).toBeVisible()
    expect(diff.getByText("new")).toBeVisible()
    expect(await diff.findByText("No text diff for this file")).toBeVisible()
    expect(diff.getByText("old")).toBeVisible()
    expect(view.getByLabelText("Diff for a.txt")).toBeVisible()
    expect(view.getByLabelText("Diff for dir/b.png")).toBeVisible()
    expect(view.getByLabelText("Change summary")).toHaveTextContent("2 files+1−1")
    expect(view.getByLabelText("Line changes in a.txt")).toHaveTextContent("+1−1")
    expect(view.queryByLabelText("Line changes in dir/b.png")).toBeNull()
    expect(within(view.getByLabelText("Changed files")).getByRole("button", { name: /^a\.txt/ })).toHaveTextContent("a.txtM+1−1")
    expect(within(view.getByLabelText("Changed files")).getByRole("button", { name: /^b\.png/ })).toHaveTextContent(/^b\.pngA$/)
  })

  it("draws the first lines of a long diff before the rest, also when its patches arrive well after the files", async () => {
    vi.useFakeTimers()
    try {
      const patchLines = ["@@ -0,0 +1,600 @@", ...Array.from({ length: 600 }, (_, index) => `+line ${index + 1}`)]
      const patchesRead = Promise.withResolvers<void>()
      api.fetchRootFileDiff.mockImplementation(async () => {
        await patchesRead.promise
        return { supported: true, status: "modified", patch: patchLines.join("\n") }
      })
      const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
      const diff = view.getByLabelText("Diff")
      await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
      expect(within(diff).getAllByText("Loading diff")).toHaveLength(2)

      patchesRead.resolve()
      const lineCounts = new Set<number>()
      for (let frame = 0; frame < 20; frame++) {
        await act(async () => { await vi.advanceTimersByTimeAsync(16) })
        lineCounts.add(diff.querySelectorAll("[data-diff-code]").length)
      }
      const [none, first, all] = lineCounts
      expect(none).toBe(0)
      expect(first).toBeGreaterThan(0)
      expect(first).toBeLessThan(patchLines.length)
      expect(all).toBe(2 * patchLines.length)
    } finally {
      vi.useRealTimers()
    }
  })

  it("does not render the changed-files tree again while patches arrive, and still marks a selected file", async () => {
    const arrive = new Map<string, () => void>()
    api.fetchRootFileDiff.mockImplementation((_root, path) => {
      const { promise, resolve } = Promise.withResolvers<Awaited<ReturnType<typeof api.fetchRootFileDiff>>>()
      arrive.set(path, () => resolve({ supported: true, status: "modified", patch: PATCH.replace("+new", `+new ${path}`) }))
      return promise
    })
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    await waitFor(() => expect([...arrive.keys()]).toEqual(["a.txt", "dir/b.png"]))
    const sidebar = within(view.getByLabelText("Changed files"))
    const rendersBeforePatches = tree.renders

    for (const [path, deliver] of arrive) {
      deliver()
      expect(await view.findByText(`new ${path}`)).toBeVisible()
    }
    expect(tree.renders).toBe(rendersBeforePatches)

    expect(sidebar.getByRole("button", { name: /^a\.txt/ })).toHaveAttribute("aria-current", "page")
    fireEvent.click(sidebar.getByRole("button", { name: /^b\.png/ }))
    expect(sidebar.getByRole("button", { name: /^b\.png/ })).toHaveAttribute("aria-current", "page")
    expect(sidebar.getByRole("button", { name: /^a\.txt/ })).not.toHaveAttribute("aria-current")
  })

  it("keeps the edited file selected while Neovim is open, and offers no editing of a deleted file", async () => {
    neovim.enabled = true
    api.fetchRootDiffFiles.mockResolvedValue({ is_git_repository: true, files: [{ path: "a.txt", status: "modified", stamp: "1", added: 1, removed: 1 }, { path: "gone.txt", status: "deleted", stamp: "1", added: 0, removed: 1 }] })
    api.fetchRootDiffContent.mockResolvedValue({ base_content: "old", content: "new" })
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    const edited = within(await view.findByLabelText("Diff for a.txt"))
    expect(within(view.getByLabelText("Diff for gone.txt")).queryByRole("button", { name: "Edit diff" })).toBeNull()

    fireEvent.click(edited.getByRole("button", { name: "Edit diff" }))
    expect(await view.findByText("neovim")).toBeVisible()

    const sidebar = within(view.getByLabelText("Changed files"))
    fireEvent.click(sidebar.getByRole("button", { name: /^gone\.txt/ }))
    expect(sidebar.getByRole("button", { name: /^a\.txt/ })).toHaveAttribute("aria-current", "page")
    expect(sidebar.getByRole("button", { name: /^gone\.txt/ })).not.toHaveAttribute("aria-current")
  })

  it("merges a change of the edited file on disk into its Neovim buffer, not text it already has", async () => {
    neovim.enabled = true
    api.fetchRootDiffContent.mockResolvedValue({ base_content: "old", content: "new" })
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    fireEvent.click(within(await view.findByLabelText("Diff for a.txt")).getByRole("button", { name: "Edit diff" }))
    await waitFor(() => expect(follow.files).toEqual(["/repo/a.txt"]))

    api.loadFileViewerText.mockResolvedValue("new")
    await act(async () => { follow.onChange("/repo/a.txt") })
    expect(neovim.setContent).not.toHaveBeenCalled()

    api.loadFileViewerText.mockResolvedValue("newer")
    await act(async () => { follow.onChange("/repo/a.txt") })
    expect(neovim.setContent).toHaveBeenCalledWith("newer", "/repo/a.txt")
  })

  it("keeps a change on disk for the restart of a stopped diff editor session", async () => {
    neovim.enabled = true
    neovim.setContent.mockReturnValue(false)
    api.fetchRootDiffContent.mockResolvedValue({ base_content: "old", content: "new" })
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    fireEvent.click(within(await view.findByLabelText("Diff for a.txt")).getByRole("button", { name: "Edit diff" }))
    await waitFor(() => expect(follow.files).toEqual(["/repo/a.txt"]))

    api.loadFileViewerText.mockResolvedValue("newer")
    await act(async () => { follow.onChange("/repo/a.txt") })
    expect(neovim.document?.content).toBe("newer")
  })

  it("writes a `:w` over the base Neovim names and takes the merged text", async () => {
    neovim.enabled = true
    api.fetchRootDiffContent.mockResolvedValue({ base_content: "old", content: "new" })
    api.writeRootFile.mockResolvedValue("theirs and mine")
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    fireEvent.click(within(await view.findByLabelText("Diff for a.txt")).getByRole("button", { name: "Edit diff" }))
    await waitFor(() => expect(follow.files).toEqual(["/repo/a.txt"]))

    await act(async () => expect(await neovim.save("mine", "/repo/a.txt", "older")).toBe("theirs and mine"))
    expect(api.writeRootFile).toHaveBeenCalledWith("/repo/a.txt", "mine", "older")
    expect(neovim.document?.content).toBe("theirs and mine")
  })

  it("keeps the session of an edited file that is renamed, and saves to the new path", async () => {
    neovim.enabled = true
    api.fetchRootDiffContent.mockResolvedValue({ base_content: "old", content: "new" })
    api.writeRootFile.mockReset().mockResolvedValue("mine")
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    fireEvent.click(within(await view.findByLabelText("Diff for a.txt")).getByRole("button", { name: "Edit diff" }))
    await view.findByText("neovim")

    act(() => announceFileMove({ from: "/repo/a.txt", to: "/repo/b.txt" }))
    expect(neovim.document).toMatchObject({ key: "/repo/a.txt", path: "/repo/b.txt" })
    expect(follow.files).toEqual(["/repo/b.txt"])

    await act(async () => { await neovim.save("mine", "/repo/b.txt", "new") })
    expect(api.writeRootFile).toHaveBeenCalledExactlyOnceWith("/repo/b.txt", "mine", "new")
  })

  it("merges folder chains without files into one sidebar row, branching folders stay separate", async () => {
    api.fetchRootDiffFiles.mockResolvedValue({ is_git_repository: true, files: [{ path: "src/ui/tree/a.ts", status: "modified", stamp: "1", added: null, removed: null }, { path: "src/ui/tree/b.ts", status: "modified", stamp: "1", added: null, removed: null }, { path: "src/lib/c.ts", status: "added", stamp: "1", added: null, removed: null }] })
    const sidebar = within(render(<DiffViewer root="/repo" onClose={() => {}} />).getByLabelText("Changed files"))
    expect(await sidebar.findByRole("button", { name: "ui/tree" })).toHaveAttribute("aria-expanded", "true")
    expect(sidebar.getByRole("button", { name: "src" })).toBeVisible()
    expect(sidebar.getByRole("button", { name: /^a\.ts/ })).toBeVisible()
  })

  it("lists a line note and marks its file", async () => {
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    await openComment(view)
    fireEvent.change(view.getByRole("textbox", { name: "Note on a.txt line 2" }), { target: { value: "say why" } })
    fireEvent.keyDown(view.getByRole("textbox"), { key: "Enter" })
    expect(view.getByText("say why")).toBeVisible()
    expect(within(view.getByLabelText("Changed files")).getByLabelText("1 notes")).toBeVisible()
  })

  it("keeps notes across remounts and shows a note whose line changed above the diff", async () => {
    const first = render(<DiffViewer root="/repo" onClose={() => {}} />)
    await openComment(first)
    fireEvent.change(first.getByRole("textbox"), { target: { value: "tighten" } })
    fireEvent.keyDown(first.getByRole("textbox"), { key: "Enter" })
    first.unmount()

    api.fetchRootFileDiff.mockResolvedValue({ supported: true, status: "modified", patch: PATCH.replace("+new", "+renewed") })
    const second = render(<DiffViewer root="/repo" onClose={() => {}} />)
    expect(await second.findByText("Line 2 changed since this note")).toBeVisible()
    expect(second.getByText("tighten")).toBeVisible()
  })

  it("copies refreshed line numbers rather than the stored anchor number", async () => {
    const writeText = vi.fn<(text: string) => Promise<void>>().mockResolvedValue()
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } })
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    await openComment(view)
    fireEvent.change(view.getByRole("textbox"), { target: { value: "explain this" } })
    fireEvent.keyDown(view.getByRole("textbox"), { key: "Enter" })

    api.fetchRootDiffFiles.mockResolvedValue({ is_git_repository: true, files: [{ path: "a.txt", status: "modified", stamp: "2", added: 2, removed: 1 }] })
    api.fetchRootFileDiff.mockResolvedValue({ supported: true, status: "modified", patch: "@@ -1,2 +1,3 @@\n+inserted\n keep\n-old\n+new" })
    fireEvent.focus(window)
    await within(view.getByLabelText("Diff")).findByText("inserted")
    fireEvent.click(view.getByRole("button", { name: "Copy review" }))
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(expect.stringContaining("`a.txt:3`")))
    expect(writeText.mock.calls[0]![0]).not.toContain("outdated")
  })

  it("comments on selected blocks in ordinary diffs and copies them without clearing drafts", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } })
    api.fetchRootFileDiff.mockImplementation(async (_root, path) => path === "a.txt" ? { supported: true, status: "modified", patch: PATCH.replace(" keep", " keep\n ") } : { supported: false })
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    const diff = within(view.getByLabelText("Diff"))
    const start = await diff.findByText("keep")
    const end = diff.getByText("new")
    selectCode(start, end, 1, 2)
    fireEvent.click(view.getByRole("button", { name: "Comment on selection" }))
    const editor = view.getByRole("textbox", { name: "Note on a.txt line 3" })
    expect(editor).toHaveFocus()
    expect(end.compareDocumentPosition(editor) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    fireEvent.change(view.getByRole("textbox"), { target: { value: "simplify this block" } })
    fireEvent.keyDown(view.getByRole("textbox"), { key: "Enter" })
    fireEvent.click(view.getByRole("button", { name: "Copy review" }))
    await view.findByRole("status")
    expect(writeText).toHaveBeenCalledWith(expect.stringContaining("Selected code:\n```\nkeep\n\nold\nnew\n```"))
    expect(writeText).toHaveBeenCalledWith(expect.stringContaining("simplify this block"))
    expect(view.getByText("simplify this block")).toBeVisible()
  })

  it("anchors to the last selected character, not an unselected next line", async () => {
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    const diff = within(view.getByLabelText("Diff"))
    const start = await diff.findByText("keep")
    selectCode(start, diff.getByText("new"), 0, 0)
    fireEvent.click(view.getByRole("button", { name: "Comment on selection" }))
    expect(view.getByRole("textbox", { name: "Note on a.txt old line 2" })).toHaveFocus()
  })

  it("keeps split-view selections on one side and dismisses the action when selection clears", async () => {
    const view = render(<DiffViewer root="/repo" onClose={() => {}} />)
    await view.findByText("new")
    fireEvent.click(view.getByRole("button", { name: "split" }))
    const diff = within(view.getByLabelText("Diff"))
    selectCode(diff.getByText("old"), diff.getByText("new"))
    expect(view.queryByRole("button", { name: "Comment on selection" })).toBeNull()
    selectCode(diff.getAllByText("keep")[1]!, diff.getByText("new"))
    expect(view.getByRole("button", { name: "Comment on selection" })).toBeVisible()
    window.getSelection()?.removeAllRanges()
    fireEvent(document, new Event("selectionchange"))
    expect(view.queryByRole("button", { name: "Comment on selection" })).toBeNull()
  })
})
