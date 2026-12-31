/** The zettelkasten shows notes by folder and finds them, moves them and changes folders, opens one as read, follows the links between notes, and leaves `[[…]]` in code alone. */
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { useState, type ComponentProps } from "react"
import { beforeEach, expect, it, vi } from "vitest"
import "@/components/content/markdown/MarkdownRenderer"
import { ApiError } from "@/lib/client"
import { linkPairs, withNoteImages, withNoteLinks } from "../noteLinks"
import { Note } from "../Note"
import { Zettelkasten } from "../Zettelkasten"

const api = vi.hoisted(() => ({
  zettelkastenNotes: vi.fn(),
  zettelkastenNote: vi.fn(),
  zettelkastenFolders: vi.fn(),
  moveZettelkastenNote: vi.fn(async () => {}),
  createZettelkastenFolder: vi.fn(async () => {}),
  renameZettelkastenFolder: vi.fn(async () => {}),
  deleteZettelkastenFolder: vi.fn(async () => {}),
  markZettelkastenNoteRead: vi.fn(async () => {}),
  deleteZettelkastenNote: vi.fn(async () => {}),
  editZettelkastenNote: vi.fn(async () => {}),
  storeZettelkastenPlot: vi.fn(async () => "![](imgs/sine-1.png)"),
}))
const documents = vi.hoisted(() => ({ listAllDocuments: vi.fn(async () => [{ path: "project/p/document/Sine.plot.json", name: "Sine.plot.json" }]), listNotes: vi.fn(async () => []) }))
vi.mock("@/lib/client/api/documents", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api/documents")>(), ...documents }))
vi.mock("@/lib/client/api/zettelkasten", () => api)
vi.mock("@/contexts/UndoDeleteContext", () => ({
  useUndoDelete: () => ({ schedule: (_key: string, _label: string, run: () => Promise<void>) => void run(), pending: () => false }),
}))

const entry = (name: string, title: string, isUnread = false, folder = "", links: string[] = []) => ({ name, folder, title, summary: `About ${title}`, tags: ["sync"], links, created: "2026-01-01", isUnread, updatedAt: "2026-01-01T00:00:00Z", length: 900 })

function Overview({ onOpen = vi.fn() }: { onOpen?: (name: string) => void }) {
  const [query, setQuery] = useState("")
  return <Zettelkasten isShown query={query} onQuery={setQuery} shownNote={null} onOpen={onOpen} />
}
const note = (actions: Partial<ComponentProps<typeof Note>> = {}) => <Note isShown name="crdt" onOpen={vi.fn()} onOpenTag={vi.fn()} onDeleted={vi.fn()} {...actions} />

beforeEach(() => {
  vi.clearAllMocks()
  api.zettelkastenNotes.mockResolvedValue([entry("crdt", "CRDTs", true, "databases"), entry("raft", "Raft", false, "", ["crdt", "missing"])])
  api.zettelkastenFolders.mockResolvedValue(["databases", "math"])
  api.zettelkastenNote.mockResolvedValue({ ...entry("crdt", "CRDTs", true), body: "Compare [[raft]].", source: "---\ntitle: CRDTs\n---\n\nCompare [[raft]].\n" })
})

it("lists the notes, marks the unread ones and searches", async () => {
  const onOpen = vi.fn()
  render(<Overview onOpen={onOpen} />)
  fireEvent.click(await screen.findByRole("button", { name: /About CRDTs/ }))
  expect(onOpen).toHaveBeenCalledWith("crdt", expect.any(String))
  expect(screen.getAllByRole("img", { name: "Unread" })).toHaveLength(1)

  fireEvent.change(screen.getByRole("searchbox", { name: "Search notes" }), { target: { value: "raft" } })
  await waitFor(() => expect(api.zettelkastenNotes).toHaveBeenCalledWith("raft", expect.anything()))
})

it("shows every folder with its notes, the unsorted ones first and empty folders too", async () => {
  render(<Overview />)
  const databases = await screen.findByRole("region", { name: "databases" })
  expect(within(databases).getByRole("button", { name: /About CRDTs/ })).toBeTruthy()
  await screen.findByRole("region", { name: "math" })
  const sections = within(screen.getByRole("region", { name: "Notes" })).getAllByRole("region")
  expect(sections.map((section) => section.getAttribute("aria-label"))).toEqual(["Unsorted", "databases", "math"])
})

it("moves a note, and creates, renames and deletes folders; only an empty one can be deleted", async () => {
  render(<Overview />)
  await screen.findByRole("region", { name: "math" })
  fireEvent.click(screen.getByRole("button", { name: "Move Raft" }))
  fireEvent.click(screen.getByRole("menuitemradio", { name: "databases" }))
  expect(api.moveZettelkastenNote).toHaveBeenCalledWith("raft", "databases")

  expect(screen.queryByRole("button", { name: "Delete databases" })).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "Delete math" }))
  expect(api.deleteZettelkastenFolder).toHaveBeenCalledWith("math")

  const nameFolder = (name: string) => {
    const field = screen.getByRole("textbox", { name: "Folder name" })
    fireEvent.change(field, { target: { value: name } })
    fireEvent.keyDown(field, { key: "Enter" })
  }
  fireEvent.click(screen.getByRole("button", { name: "New folder" }))
  nameFolder("physics")
  await waitFor(() => expect(api.createZettelkastenFolder).toHaveBeenCalledWith("physics"))
  await waitFor(() => expect(screen.queryByRole("textbox", { name: "Folder name" })).toBeNull())
  fireEvent.click(screen.getByRole("button", { name: "Rename databases" }))
  nameFolder("storage")
  await waitFor(() => expect(api.renameZettelkastenFolder).toHaveBeenCalledWith("databases", "storage"))
})

it("marks an opened note as read and follows a link to another note", async () => {
  const onOpen = vi.fn()
  render(note({ onOpen }))
  fireEvent.click(await screen.findByRole("link", { name: "Raft" }))
  expect(onOpen).toHaveBeenCalledWith("raft")
  expect(api.markZettelkastenNoteRead).toHaveBeenCalledWith("crdt")
})

it("names the notes that link to the open one and its tags", async () => {
  const onOpen = vi.fn()
  const onOpenTag = vi.fn()
  render(note({ onOpen, onOpenTag }))
  fireEvent.click(within(await screen.findByRole("region", { name: "Linked from" })).getByRole("button", { name: /Raft/ }))
  expect(onOpen).toHaveBeenLastCalledWith("raft")
  fireEvent.click(screen.getByRole("button", { name: "#sync" }))
  expect(onOpenTag).toHaveBeenCalledWith("sync")
})

it("shows the notes as a graph that opens them", async () => {
  const onOpen = vi.fn()
  render(<Overview onOpen={onOpen} />)
  await screen.findByRole("region", { name: "databases" })
  fireEvent.click(screen.getByRole("button", { name: "Show graph" }))
  fireEvent.click(within(screen.getByRole("group", { name: "Graph of notes" })).getByRole("button", { name: "Raft" }))
  expect(onOpen).toHaveBeenCalledWith("raft", expect.any(String))
  expect(screen.queryByRole("region", { name: "databases" })).toBeNull()
})

it("moves the graph of notes with two fingers and zooms it with a pinch", async () => {
  // The picture is drawn at half size, so 10 px on screen are 20 of its units
  const screenMatrix = { a: 0.5, inverse: () => ({}) }
  vi.stubGlobal("DOMPoint", class { matrixTransform() { return { x: 0, y: 0 } } })
  render(<Overview />)
  await screen.findByRole("region", { name: "databases" })
  fireEvent.click(screen.getByRole("button", { name: "Show graph" }))
  const graph = screen.getByRole("group", { name: "Graph of notes" })
  Object.assign(graph, { getScreenCTM: () => screenMatrix, viewBox: { baseVal: { x: 0, y: 0, width: 800, height: 600 } } })
  const drawing = graph.querySelector("g")!
  fireEvent.wheel(graph, { deltaX: 10, deltaY: 5 })
  expect(drawing.getAttribute("transform")).toBe("translate(-20,-10) scale(1)")
  fireEvent.wheel(graph, { deltaY: -10, ctrlKey: true })
  expect(drawing.getAttribute("transform")).toMatch(/scale\(1\.1/)
  vi.unstubAllGlobals()
})

it("connects two notes once, and only notes that exist", () => {
  expect(linkPairs([entry("b", "B", false, "", ["a", "b", "gone"]), entry("a", "A", false, "", ["b"])])).toEqual([["a", "b"]])
})

it("edits a note with its header, keeps unsaved text when the note is left, and shows why a save was refused", async () => {
  const source = "---\ntitle: CRDTs\n---\n\nCompare [[raft]].\n"
  const { unmount } = render(note())
  fireEvent.click(await screen.findByRole("button", { name: "Edit note" }))
  const field = await screen.findByRole<HTMLTextAreaElement>("textbox", { name: "Note text" })
  expect(field.value).toBe(source)
  fireEvent.change(field, { target: { value: "mine" } })
  unmount()

  render(note())
  expect((await screen.findByRole<HTMLTextAreaElement>("textbox", { name: "Note text" })).value).toBe("mine")
  api.editZettelkastenNote.mockRejectedValueOnce(new Error("The note crdt was changed meanwhile."))
  fireEvent.click(screen.getByRole("button", { name: "Save" }))
  await screen.findByText("The note crdt was changed meanwhile.")
  fireEvent.keyDown(screen.getByRole("textbox", { name: "Note text" }), { key: "s", ctrlKey: true })
  expect(await screen.findByRole("article", { name: "CRDTs" })).toBeTruthy()
  expect(api.editZettelkastenNote).toHaveBeenLastCalledWith("crdt", "mine", source)
})

it("deletes a note and says so", async () => {
  const onDeleted = vi.fn()
  render(note({ onDeleted }))
  fireEvent.click(await screen.findByRole("button", { name: "Delete note" }))
  expect(api.deleteZettelkastenNote).toHaveBeenCalledWith("crdt")
  expect(onDeleted).toHaveBeenCalled()
})

it("saves over a note changed meanwhile only when the user says so", async () => {
  render(note())
  fireEvent.click(await screen.findByRole("button", { name: "Edit note" }))
  fireEvent.change(await screen.findByRole("textbox", { name: "Note text" }), { target: { value: "mine" } })
  expect(screen.queryByRole("button", { name: "Overwrite" })).toBeNull()
  api.editZettelkastenNote.mockRejectedValueOnce(new ApiError("The note crdt was changed meanwhile.", 409, "conflict"))
  fireEvent.click(screen.getByRole("button", { name: "Save" }))
  const overwrite = await screen.findByRole("button", { name: "Overwrite" })
  const current = await api.zettelkastenNote("crdt")
  api.zettelkastenNote.mockResolvedValueOnce({ ...current, source: "theirs" })
  fireEvent.click(overwrite)
  expect(await screen.findByRole("article", { name: "CRDTs" })).toBeTruthy()
  expect(api.editZettelkastenNote).toHaveBeenLastCalledWith("crdt", "mine", "theirs")
})

it("forgets the unsaved text of a deleted note", async () => {
  const { unmount } = render(note())
  fireEvent.click(await screen.findByRole("button", { name: "Edit note" }))
  fireEvent.change(await screen.findByRole("textbox", { name: "Note text" }), { target: { value: "mine" } })
  fireEvent.click(screen.getByRole("button", { name: "Delete note" }))
  await waitFor(() => expect(api.deleteZettelkastenNote).toHaveBeenCalledWith("crdt"))
  unmount()

  render(note())
  expect(await screen.findByRole("article", { name: "CRDTs" })).toBeTruthy()
  expect(screen.queryByRole("textbox", { name: "Note text" })).toBeNull()
})

it("turns note links into Markdown links outside code only", () => {
  const titleOf = (name: string) => (name === "raft" ? "Raft" : undefined)
  expect(withNoteLinks("[[raft]] and [[no|text]]", titleOf)).toBe("[Raft](#zettelkasten/raft) and [text](#zettelkasten/no)")
  for (const code of ["`[[raft]]`", "```mermaid\nA[[raft]]\n```", "```\n[[raft]]"]) expect(withNoteLinks(code, titleOf)).toBe(code)
  expect(withNoteLinks("```\n[[raft]]\n```\n[[raft]]", titleOf)).toBe("```\n[[raft]]\n```\n[Raft](#zettelkasten/raft)")
})

it("reads the zettelkasten's own images through the backend, not those in code or from elsewhere", () => {
  const shown = "/api/pi/zettelkasten/image?name=sine-1.png"
  expect(withNoteImages("![](imgs/sine-1.png)")).toBe(`![](${shown})`)
  expect(withNoteImages("![A wave](imgs/sine-1.png)")).toBe(`![A wave](${shown})`)
  for (const untouched of ["`![](imgs/sine-1.png)`", "```\n![](imgs/sine-1.png)\n```", "![](https://a.example/imgs/sine-1.png)", "![](imgs/../secret.png)"]) {
    expect(withNoteImages(untouched)).toBe(untouched)
  }
})

it.each([
  ["at the end while no cursor was placed", 0, "---\ntitle: CRDTs\n---\n\nFirst\nSecond\n\n![](imgs/sine-1.png)\n"],
  ["at the end when the cursor is in the header", 6, "---\ntitle: CRDTs\n---\n\nFirst\nSecond\n\n![](imgs/sine-1.png)\n"],
  ["below the line of the cursor", 25, "---\ntitle: CRDTs\n---\n\nFirst\n\n![](imgs/sine-1.png)\n\nSecond\n"],
])("inserts a saved plot %s", async (_where, cursor, expected) => {
  api.zettelkastenNote.mockResolvedValue({ ...entry("crdt", "CRDTs"), body: "First", source: "---\ntitle: CRDTs\n---\n\nFirst\nSecond\n" })
  render(note())
  fireEvent.click(await screen.findByRole("button", { name: "Edit note" }))
  const text = await screen.findByRole<HTMLTextAreaElement>("textbox", { name: "Note text" })
  text.setSelectionRange(cursor, cursor)
  fireEvent.click(screen.getByRole("button", { name: "Insert plot or diagram" }))
  fireEvent.click(await screen.findByText("Sine"))
  await waitFor(() => expect(text.value).toBe(expected))
  expect(api.storeZettelkastenPlot).toHaveBeenCalledWith("project/p/document/Sine.plot.json")
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
})

it("saves and inserts more only once a plot is inserted, and a plot that arrives after Cancel does not bring the dropped text back", async () => {
  const reference = Promise.withResolvers<string>()
  api.storeZettelkastenPlot.mockImplementationOnce(() => reference.promise)
  render(note())
  fireEvent.click(await screen.findByRole("button", { name: "Edit note" }))
  fireEvent.change(await screen.findByRole("textbox", { name: "Note text" }), { target: { value: "mine" } })
  fireEvent.click(screen.getByRole("button", { name: "Insert plot or diagram" }))
  fireEvent.click(await screen.findByText("Sine"))
  await waitFor(() => expect(screen.getByRole<HTMLButtonElement>("button", { name: "Save" }).disabled).toBe(true))
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Insert plot or diagram" }).disabled).toBe(true)
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
  await act(async () => reference.resolve("![](imgs/late.png)"))

  fireEvent.click(await screen.findByRole("button", { name: "Edit note" }))
  const text = await screen.findByRole<HTMLTextAreaElement>("textbox", { name: "Note text" })
  await waitFor(() => expect(text.value).toContain("title: CRDTs"))
  expect(text.value).not.toContain("late.png")
  expect(text.value).not.toContain("mine")
})
