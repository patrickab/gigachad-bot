// Tests of the `.docs` wiki view: its page tree (repoWiki) and the composer's repo label (PiTopBar), which opens the wiki in
// the file panel only for a mounted repository with a `.docs` folder, where a relative link to another page opens that page.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import type { FileTreeNode } from "@/lib/domain/files"

const api = vi.hoisted(() => ({
  fileRootTree: vi.fn(),
  loadFileViewerText: vi.fn(),
  fetchPiRepositories: vi.fn(async () => []),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))
vi.mock("@/lib/client/streams/changes", () => ({ subscribeToChanges: () => () => {}, syncCursorReady: async () => {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { resetResources } from "@/lib/client"
import { PiRepoLabel } from "../PiTopBar"
import { wikiTree, type WikiNode } from "../repoWiki"

const REPO = "/git/repo"
const DOCS = `${REPO}/.docs`
const file = (path: string): FileTreeNode => ({ name: path.split("/").at(-1)!, path, type: "file" })
const folder = (path: string, children: FileTreeNode[]): FileTreeNode => ({ name: path.split("/").at(-1)!, path, type: "folder", children })
const DOCS_FOLDER = folder(DOCS, [
  file(`${DOCS}/ui.md`),
  folder(`${DOCS}/map`, [
    file(`${DOCS}/map/db.md`),
    folder(`${DOCS}/map/db`, [file(`${DOCS}/map/db/schema.md`)]),
    file(`${DOCS}/map/README.md.md`),
    folder(`${DOCS}/map/empty`, [file(`${DOCS}/map/empty/notes.txt`)]),
  ]),
  file(`${DOCS}/module-map.md`),
  folder(`${DOCS}/adr`, [file(`${DOCS}/adr/0001-pi.md`)]),
])
const rootWith = (children: FileTreeNode[]): FileTreeNode => ({ name: "repo", path: REPO, mount: REPO, type: "root", children })
const PAGE_TEXTS: Record<string, string> = {
  [`${DOCS}/module-map.md`]: "# Module map\n\n- [db](map/db.md)",
  [`${DOCS}/map/db.md`]: "# db page",
}

/** Each row as `label` or `label -> page relative to .docs`, nested rows indented. */
const rows = (nodes: WikiNode[], indent = ""): string[] => nodes.flatMap((node) => [
  `${indent}${node.label}${node.page === null ? "" : ` -> ${node.page.slice(DOCS.length + 1)}`}`,
  ...rows(node.children, `${indent}  `),
])

describe("wikiTree", () => {
  it("lists module-map first, then pages and folders by name, a folder's page on its row, folders without pages dropped", () => {
    expect(rows(wikiTree(DOCS_FOLDER))).toEqual([
      "module-map -> module-map.md",
      "ui -> ui.md",
      "adr",
      "  0001-pi -> adr/0001-pi.md",
      "map",
      "  README.md -> map/README.md.md",
      "  db -> map/db.md",
      "    schema -> map/db/schema.md",
    ])
  })
})

describe("PiRepoLabel", () => {
  beforeEach(() => {
    resetResources()
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
    api.loadFileViewerText.mockImplementation(async (path: string) => PAGE_TEXTS[path] ?? "")
  })
  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  const renderLabel = () => render(
    <TabContext.Provider value={{ tab: { id: "tab-1" } } as TabContextValue}>
      <FilePanelProvider>
        <PiRepoLabel repo={REPO} />
        <FilePanelSlot />
      </FilePanelProvider>
    </TabContext.Provider>,
  )

  it("opens the wiki at the module map, and a relative link opens its page there", async () => {
    api.fileRootTree.mockResolvedValue({ enabled: true, tree: [rootWith([DOCS_FOLDER, file(`${REPO}/README.md`)])] })
    renderLabel()

    fireEvent.click(await screen.findByRole("button", { name: "Open the docs of repo" }))
    const wiki = await screen.findByRole("region", { name: "repo docs" })
    expect(await within(wiki).findByRole("heading", { name: "Module map" })).toBeInTheDocument()

    fireEvent.click(within(wiki).getByRole("link", { name: "db" }))
    expect(await within(wiki).findByRole("heading", { name: "db page" })).toBeInTheDocument()
    expect(within(wiki).getByRole("article", { name: "db.md" })).toBeInTheDocument()
  })

  it("stays a plain label when the repository has no .docs", async () => {
    api.fileRootTree.mockResolvedValue({ enabled: true, tree: [rootWith([file(`${REPO}/README.md`)])] })
    renderLabel()

    await vi.waitFor(() => expect(api.fileRootTree).toHaveBeenCalled())
    await act(async () => {})
    fireEvent.click(screen.getByText("repo"))
    expect(screen.queryByRole("button", { name: "Open the docs of repo" })).toBeNull()
    expect(screen.queryByRole("region", { name: "repo docs" })).toBeNull()
  })
})
