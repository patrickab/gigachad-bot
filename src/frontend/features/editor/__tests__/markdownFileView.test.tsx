// A Markdown file opened from a chat shows in the file panel as a page to edit, also where Neovim is on.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { announceFileMove } from "@/lib/client"
import { FilePanelProvider, FilePanelSlot, useOpenFile } from "../FilePanel"
import { RootFileView } from "../RootFileView"

vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: true, enabled: true, setPreferred: () => {} }) }))
vi.mock("@/lib/client", async (original) => ({
  ...await original<object>(), syncCursorReady: async () => {}, loadFileViewerText: async () => "# Title\n\nfirst\n\nsecond",
}))
vi.mock("@/hooks/useFollowFiles", () => ({ useFollowFiles: () => {} }))
vi.mock("../InsertVisual", () => ({ InsertVisual: () => null, loadDiagram: vi.fn() }))
vi.mock("../NeovimEditor", () => ({ NeovimEditor: () => <div>terminal</div>, useNeovimTerminal: vi.fn() }))
vi.mock("@/components/content/LaTeXMarkdown", () => ({
  LaTeXMarkdown: () => <div data-markdown-root><div><h1>Title</h1><p>first</p><p>second</p></div></div>,
}))

const neovim = vi.hoisted(() => ({ saveAll: async () => {} }))
vi.mock("../useWorkbenchEditor", () => ({
  useWorkbenchEditor: ({ path }: { path: string }) => ({ content: "", loadError: null, terminal: null, status: { state: "running" }, reveal: () => {}, saveAll: () => neovim.saveAll(), path }),
}))

function OpenButtons() {
  const openFile = useOpenFile()
  return <>{["/p/a.py", "/p/plan.md", "/p/x.ipynb"].map((path) => <button key={path} onClick={() => openFile(path)}>open {path}</button>)}</>
}
const open = (path: string) => act(async () => { fireEvent.click(screen.getByRole("button", { name: `open ${path}` })) })

it("saves the text file's unsaved edits before a Markdown file takes its place, and stays when it cannot", async () => {
  neovim.saveAll = vi.fn().mockRejectedValueOnce(new Error("disk full")).mockResolvedValue(undefined)
  render(<FilePanelProvider><OpenButtons /><FilePanelSlot /></FilePanelProvider>)
  await open("/p/a.py")
  await screen.findByText("terminal")
  await open("/p/plan.md")
  expect(screen.getByText("disk full")).toBeInTheDocument()
  expect(screen.getByText("terminal")).toBeInTheDocument()

  await open("/p/plan.md")
  expect(await screen.findByText("Title")).toBeInTheDocument()
  expect(neovim.saveAll).toHaveBeenCalledTimes(2)
})

it("saves the text file's unsaved edits before a notebook takes its place", async () => {
  neovim.saveAll = vi.fn().mockRejectedValueOnce(new Error("disk full"))
  render(<FilePanelProvider><OpenButtons /><FilePanelSlot /></FilePanelProvider>)
  await open("/p/a.py")
  await screen.findByText("terminal")
  await open("/p/x.ipynb")
  expect(screen.getByText("disk full")).toBeInTheDocument()
  expect(screen.getByText("terminal")).toBeInTheDocument()
})

it("follows a rename of the shown file and scrolls to an asked line only once", async () => {
  const shown = vi.fn()
  Element.prototype.scrollIntoView = shown
  const onPathChange = vi.fn()
  render(<FilePanelProvider><RootFileView path="/p/a.md" at={{ line: 5 }} onPathChange={onPathChange} onClose={() => {}} /><FilePanelSlot /></FilePanelProvider>)
  await waitFor(() => expect(shown).toHaveBeenCalledTimes(1))
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Show the source" })) })
  await act(async () => { fireEvent.click(await screen.findByRole("button", { name: "Show the page" })) })
  expect(await screen.findByText("second")).toBeInTheDocument()
  expect(shown).toHaveBeenCalledTimes(1)

  act(() => announceFileMove({ from: "/p/other.md", to: "/p/x.md" }))
  act(() => announceFileMove({ from: "/p/a.md", to: "/p/b.md" }))
  expect(onPathChange.mock.calls).toEqual([["/p/b.md"]])
})

it("opens as a page at the asked line, without a terminal", async () => {
  const shown = vi.fn()
  Element.prototype.scrollIntoView = function scrolled(this: Element) { shown(this.textContent) }
  render(<FilePanelProvider><RootFileView path="/p/a.md" at={{ line: 5 }} onPathChange={() => {}} onClose={() => {}} /><FilePanelSlot /></FilePanelProvider>)
  expect(await screen.findByText("second")).toBeInTheDocument()
  await waitFor(() => expect(shown).toHaveBeenCalledWith("second"))
  expect(screen.queryByText("terminal")).toBeNull()
})
