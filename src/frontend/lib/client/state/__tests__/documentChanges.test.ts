// What a delete, rename or move of a document announces and reads again.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { deleteDocument, moveDocument, moveDocumentToFolder, renameDocument } from "../documentChanges"
import { onFileChange, onFileMove, onFileRemoval } from "../fileEvents"
import { resetResources } from "../resource"
import { notesResource, projectDocumentsResource, projectsResource } from "../resources"

const requests = vi.hoisted(() => ({
  removeDocument: vi.fn(), renameDocument: vi.fn(), moveDocument: vi.fn(), moveDocumentToFolder: vi.fn(),
}))
vi.mock("../../api/documents", () => requests)
const reads = vi.hoisted(() => ({
  listNotes: vi.fn(async () => []), listProjectDocuments: vi.fn(async (_slug: string) => []),
  listAllDocuments: vi.fn(async () => []), listProjects: vi.fn(async () => []),
}))
vi.mock("../../api", () => reads)
vi.mock("../../streams/changes", () => ({ subscribeToChanges: () => () => {}, syncCursorReady: async () => {} }))

const NOTES = "project/proj/document/notes.md"

let announced: string[] = []
let stops: (() => void)[] = []

beforeEach(async () => {
  announced = []
  const lists = [notesResource, projectDocumentsResource("proj"), projectDocumentsResource("next"), projectsResource]
  stops = [
    onFileRemoval((path) => announced.push(`removed ${path}`)),
    onFileMove(({ from, to }) => announced.push(`moved ${from} to ${to}`)),
    onFileChange(() => true, (path) => announced.push(`changed ${path}`)),
    // Only watched lists are read again.
    ...lists.map((list) => list.subscribe(() => {})),
  ]
  await Promise.all(lists.map((list) => list.load()))
  vi.clearAllMocks()
})

afterEach(() => {
  stops.forEach((stop) => stop())
  resetResources()
})

/** The lists read since the change: "notes", "projects" and the slug of each project's documents. */
const readLists = () => [
  ...reads.listNotes.mock.calls.map(() => "notes"),
  ...reads.listProjects.mock.calls.map(() => "projects"),
  ...reads.listProjectDocuments.mock.calls.map(([slug]) => slug),
].sort()

describe("document changes", () => {
  it.each([
    {
      change: "a delete",
      run: () => deleteDocument("proj", NOTES),
      request: requests.removeDocument,
      answer: [NOTES],
      announcements: [`removed ${NOTES}`],
      lists: ["proj"],
    },
    {
      change: "a rename",
      run: () => renameDocument("proj", NOTES, "ideas"),
      request: requests.renameDocument,
      answer: { path: "project/proj/document/ideas.md", changed: ["/work/paper.tex"] },
      announcements: [`moved ${NOTES} to project/proj/document/ideas.md`, "changed /work/paper.tex"],
      lists: ["proj", "projects"],
    },
    {
      change: "a move into a project",
      run: () => moveDocument(NOTES, "proj", "next"),
      request: requests.moveDocument,
      answer: { path: "project/next/document/notes.md" },
      announcements: [`moved ${NOTES} to project/next/document/notes.md`],
      lists: ["next", "proj"],
    },
    {
      change: "a move into a folder",
      run: () => moveDocumentToFolder(NOTES, "/source"),
      request: requests.moveDocumentToFolder,
      answer: { path: "/source/notes.md" },
      announcements: [`moved ${NOTES} to /source/notes.md`],
      lists: ["proj"],
    },
  ])("$change announces its files and reads the affected lists", async ({ run, request, answer, announcements, lists }) => {
    request.mockResolvedValue(answer)

    await run()

    expect(announced).toEqual(announcements)
    expect(readLists()).toEqual(lists)
  })

  it.each([
    { change: "delete", run: () => deleteDocument("proj", NOTES), request: requests.removeDocument },
    { change: "rename", run: () => renameDocument("proj", NOTES, "ideas"), request: requests.renameDocument },
    { change: "move into a project", run: () => moveDocument(NOTES, "proj", "next"), request: requests.moveDocument },
    { change: "move into a folder", run: () => moveDocumentToFolder(NOTES, "/source"), request: requests.moveDocumentToFolder },
  ])("a refused $change announces nothing", async ({ run, request }) => {
    request.mockRejectedValue(new Error("refused"))

    await expect(run()).rejects.toThrow("refused")

    expect(announced).toEqual([])
  })
})
