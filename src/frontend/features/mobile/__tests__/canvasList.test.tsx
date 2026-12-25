import { render, screen, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { canvasHref } from "@/features/mobile/routes"
import type { ProjectDocument, ProjectListItem } from "@/lib/domain/projects"

const document = (path: string, name = path.split("/").pop()!): ProjectDocument => ({ path, name, mime: "application/octet-stream" })
const project = (slug: string, name: string): ProjectListItem => ({ slug, name, archived: false, linked_root: null, folder: null, tabs: [], file_names: {} })

const NOTES = [document("notes/ideas.canvas"), document("notes/todo.md")]
const PROJECTS = [project("thesis", "Thesis"), project("empty", "Empty")]
const DOCUMENTS_BY_SLUG: Record<string, ProjectDocument[]> = {
  thesis: [
    document("project/thesis/document/outline.canvas", "Outline.canvas"),
    document("/home/user/thesis/board.canvas"),
    document("project/thesis/document/paper.pdf"),
  ],
  empty: [document("project/empty/document/readme.md")],
}

vi.mock("@/lib/client", async (importOriginal) => {
  const client = await importOriginal<typeof import("@/lib/client")>()
  return {
    ...client,
    notesResource: client.createResource(async () => NOTES),
    projectsResource: client.createResource(async () => PROJECTS),
    projectDocumentsResource: client.resourceFamily(async (slug) => DOCUMENTS_BY_SLUG[slug] ?? []),
    watchDocumentLists: () => () => {},
  }
})

const { CanvasList } = await import("@/features/mobile/canvas/CanvasList")

describe("CanvasList", () => {
  it("lists global and per-project canvases, each linking to its canvas route", async () => {
    render(<CanvasList />)

    const global = await screen.findByRole("region", { name: "Global" })
    const thesis = await screen.findByRole("region", { name: "Thesis" })
    const linksOf = (region: HTMLElement) => within(region).getAllByRole("link").map((link) => [link.textContent, link.getAttribute("href")])

    expect(linksOf(global)).toEqual([["ideas", canvasHref("notes/ideas.canvas")]])
    expect(linksOf(thesis)).toEqual([
      ["Outline", canvasHref("project/thesis/document/outline.canvas")],
      ["board", canvasHref("/home/user/thesis/board.canvas")],
    ])
    expect(screen.queryByRole("region", { name: "Empty" })).toBeNull()
    expect(screen.getAllByRole("link")).toHaveLength(3)
  })
})
