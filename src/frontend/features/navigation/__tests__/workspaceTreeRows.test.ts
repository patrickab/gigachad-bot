// @vitest-environment node
import { describe, expect, it, vi } from "vitest"
import type { FileTreeItem } from "@/components/ui/file-tree/FileTree"
import type { FileTreeNode } from "@/lib/domain/files"
import type { BranchMeta } from "@/lib/domain/histories"
import type { ProjectDocument } from "@/lib/domain/projects"
import { projectItems, workspaceItems } from "../workspaceTree"

const MOUNT = "/code/repo"
const noop = () => {}

/** 50 folders of 100 files in one mount, 30 projects of 2000 chats each. */
function fixture() {
  const tree: FileTreeNode = {
    name: "repo", path: MOUNT, type: "root",
    children: Array.from({ length: 50 }, (_, folder) => ({
      name: `d${folder}`, path: `${MOUNT}/d${folder}`, type: "folder" as const,
      children: Array.from({ length: 100 }, (_, file) => ({ name: `f${file}.md`, path: `${MOUNT}/d${folder}/f${file}.md`, type: "file" as const })),
    })),
  }
  const projects = Array.from({ length: 30 }, (_, project) => ({ slug: `p${project}`, name: `P${project}`, folder: null, tabs: [] }))
  const meta: Record<string, BranchMeta> = {}
  for (const { slug } of projects) {
    for (let chat = 0; chat < 2000; chat++) meta[`${slug}/c${chat}.json`] = { chat_id: null, parent_id: null, branch_message_idx: null, children: [], qa_count: 1, has_parent_diverged: false }
  }
  let visited = 0
  const branchMeta = new Proxy(meta, { get: (target, key: string) => { visited++; return target[key] } })
  return { tree, projects, branchMeta, visited: () => visited }
}

/** Rows built for files and folders of the mount, at any depth. */
const mountRows = (items: FileTreeItem<string>[]): number => items.reduce((total, item) =>
  total + (item.id.startsWith(`${MOUNT}/`) ? 1 : 0) + mountRows(item.children ?? []) + mountRows(item.sections ?? []), 0)

function build(expanded: ReadonlySet<string>) {
  const { tree, projects, branchMeta, visited } = fixture()
  const rows = { renameOf: () => undefined, renameFile: async () => {}, moveToFolder: async () => {}, createLatexFile: async () => {}, isExpanded: (id: string) => expanded.has(id) }
  const roots = projectItems({
    ...rows, projects, showsSessions: true, plugins: {}, branchMeta, pending: () => false, hasArchitecture: () => false, documents: {}, notes: [], visibleRootFiles: [],
    activeProjectSlug: null, appMode: "chat", activeFile: null, activeQaIndex: null,
  } as unknown as Parameters<typeof projectItems>[0])
  const items = workspaceItems(roots, {
    ...rows, projects, pending: () => false, rootTreeData: [tree], unmounted: [], unused: [], archived: new Set(),
    folder: () => null, sessions: { directoryCode: () => null, directoryActions: () => [] }, showsSessions: true, modeButtons: () => [], onItemOpen: noop,
  } as unknown as Parameters<typeof workspaceItems>[1])
  return { items, visited: visited() }
}

/** The Files rows of a project that lists `paper.pdf` and `markdown`, with the recorded deletions. */
function fileRows(markdown: ProjectDocument) {
  const pdf: ProjectDocument = { path: "PDFs/paper.pdf", name: "paper.pdf", mime: "application/pdf" }
  const remove = vi.fn()
  const [project] = projectItems({
    projects: [{ slug: "p", name: "P", tabs: [] }], plugins: {}, branchMeta: {}, visibleRootFiles: [], notes: [], documents: { p: [pdf, markdown] },
    pending: () => false, hasArchitecture: () => false, renameOf: () => undefined, remove,
  } as unknown as Parameters<typeof projectItems>[0])
  const rows = project.sections!.find((section) => section.label === "Files")!.children!
  return { rows, remove, pdf }
}

describe("workspace tree rows", () => {
  const markdown: ProjectDocument = { path: "project/p/document/paper.md", name: "paper.md", mime: "text/markdown" }

  it("keeps a user's Markdown beside a PDF of its name in its own row and leaves it when the PDF is deleted", () => {
    const { rows, remove, pdf } = fileRows(markdown)
    expect(rows.map((row) => row.label)).toEqual(["paper.pdf", "paper.md"])

    rows[0].onDelete!()

    expect(remove).toHaveBeenCalledWith(pdf, "p", [])
  })

  it("gives a PDF's extraction no row and deletes it with the PDF", () => {
    const extraction = { ...markdown, extraction_of: "PDFs/paper.pdf" }
    const { rows, remove, pdf } = fileRows(extraction)
    expect(rows.map((row) => row.label)).toEqual(["paper.pdf"])

    rows[0].onDelete!()

    expect(remove).toHaveBeenCalledWith(pdf, "p", [extraction])
  })

  it("draws a project with a folder over that folder, one without as before", () => {
    const projects = [{ slug: "linked", folder: MOUNT }, { slug: "plain", folder: null }]
    const roots = projects.map(({ slug }): FileTreeItem<string> => ({ id: slug, label: slug, type: "root", children: [] }))
    const tree: FileTreeNode = { name: "repo", path: MOUNT, type: "root", children: [{ name: "a.md", path: `${MOUNT}/a.md`, type: "file" }] }

    const [linked, plain, ...rest] = workspaceItems(roots, {
      projects, pending: () => false, rootTreeData: [tree], unmounted: [], unused: [], archived: new Set(), renameOf: () => undefined,
      isExpanded: () => true, folder: () => null, sessions: { directoryCode: () => null, directoryActions: () => [] }, showsSessions: true, modeButtons: () => [],
    } as unknown as Parameters<typeof workspaceItems>[1])

    expect(linked.children!.map((row) => row.label)).toEqual(["a.md"])
    expect(plain).toBe(roots[1])
    expect(rest).toEqual([])
  })

  it("builds rows for expanded folders only and scans the chats once", () => {
    const collapsed = build(new Set())
    expect(mountRows(collapsed.items)).toBe(50)
    // One pass over the 60,000 chats, plus each chat's own lookup for its badge
    expect(collapsed.visited).toBe(120_000)
    expect(mountRows(build(new Set([`${MOUNT}/d3`])).items)).toBe(150)
  })
})
