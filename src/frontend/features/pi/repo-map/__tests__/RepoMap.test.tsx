// Tests the repo map as a mode: what a repository's name in the composer opens in the sidebar, the middle and the side panel.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { FileTreeNode } from "@/lib/domain/files"

const api = vi.hoisted(() => ({
  fileRootTree: vi.fn(),
  loadFileViewerText: vi.fn(),
  fetchPiRepositories: vi.fn(async () => []),
  readRepoMapGraph: vi.fn(),
  readRepoMapPage: vi.fn(),
  readRepoMapSearchIndex: vi.fn(),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))
vi.mock("@/lib/client/streams/changes", () => ({ subscribeToChanges: () => () => {}, syncCursorReady: async () => {} }))
const access = vi.hoisted(() => ({ isHost: false }))
vi.mock("@/contexts/SettingsContext", () => ({ useHostAccess: () => access.isHost, useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

// jsdom has no canvas
vi.mock("@/lib/repo-map/canvas", () => ({ mountCanvas: () => () => {} }))

import { frontTab } from "@/components/ui/snap-view/content"
import { floatView, openViews, type OpenView } from "@/components/ui/snap-view/openViews"
import { leaveMode, stepOutOfMode } from "@/components/ui/snap-view/sidebarTools"
import type { DirectoryPage, MapGraph } from "@/lib/domain/repoMap"
import { PiRepoLabel } from "../../PiTopBar"
import { frontThread } from "../../frontThread"
import { RepoDocPage } from "../RepoDocs"
import { RepoGraph } from "../RepoGraph"
import { RepoMapSidebar } from "../RepoMapSidebar"
import { RepoNodePage } from "../RepoNodePage"
import { wikiTree, type WikiNode } from "../repoWiki"
import { openGraph, openNode, showRepoView } from "../snapRepoMapView"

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

const GRAPH: MapGraph = {
  repository: "repo", parseErrorFileCount: 0, viewsHash: "1", edges: [],
  nodes: [
    { id: "/", path: "", kind: "directory", state: "current", summary: null },
    { id: "src/", path: "src", kind: "directory", state: "stale", summary: "Sources" },
    { id: "src/main.ts", path: "src/main.ts", kind: "file", state: "current", summary: "Starts" },
  ],
}

/** The open views as `kind path`, with where each lies. */
const shown = () => openViews.get().map(({ kind, path, isStage, dockedIn }: OpenView) => `${isStage ? "middle" : dockedIn === "sidebar" ? "sidebar" : "side"} ${kind} ${path}`).sort()
const inMiddle = (kind: string, ...entry: string[]) => `middle ${kind} ${JSON.stringify(entry)}`

describe("the repo map", () => {
  beforeEach(() => {
    access.isHost = true
    frontTab.set("tab-1")
    api.fileRootTree.mockResolvedValue({ enabled: true, tree: [rootWith([DOCS_FOLDER])] })
    api.readRepoMapGraph.mockResolvedValue({ value: GRAPH, revision: null })
    api.loadFileViewerText.mockResolvedValue("")
  })
  afterEach(() => {
    act(() => { leaveMode(); openViews.set([]) })
    frontTab.set(null)
  })

  const openMap = async () => {
    render(<PiRepoLabel repo={REPO} />)
    fireEvent.click(await screen.findByRole("button", { name: "Explore repo" }))
  }
  /** The sidebar as the app shows it for the open mode. */
  const renderSidebar = () => {
    const tool = openViews.get().find(({ kind }) => kind === "repo-map")!
    return render(<RepoMapSidebar id={tool.id} view={tool.path as "map"} projectRepo={tool.repo ?? null} />)
  }

  it("opens its list in the sidebar with the graph in the middle, and the second click closes both", async () => {
    await openMap()
    expect(shown()).toEqual([inMiddle("repo-map-graph", REPO), "sidebar repo-map map"])

    fireEvent.click(screen.getByRole("button", { name: "Explore repo" }))
    expect(shown()).toEqual([])
  })

  it("opens a file's page in the side panel and keeps the graph in the middle", async () => {
    await openMap()
    renderSidebar()

    fireEvent.click(await screen.findByRole("button", { name: /^src/ }))
    fireEvent.click(screen.getByRole("button", { name: "main.ts" }))
    expect(shown()).toEqual([inMiddle("repo-map-graph", REPO), `side repo-map-node ${JSON.stringify([REPO, "src/main.ts"])}`, "sidebar repo-map map"])
  })

  it("goes back one step at a time: the page, the graph, then the list", async () => {
    await openMap()
    renderSidebar()
    fireEvent.click(await screen.findByRole("button", { name: /^src/ }))

    act(() => { stepOutOfMode() })
    expect(shown()).toEqual([inMiddle("repo-map-graph", REPO), "sidebar repo-map map"])
    act(() => { stepOutOfMode() })
    expect(shown()).toEqual(["sidebar repo-map map"])
    act(() => { stepOutOfMode() })
    expect(shown()).toEqual([])
  })

  it("puts the docs' first page in the middle on its switch and lists the pages", async () => {
    await openMap()
    renderSidebar()

    fireEvent.click(await screen.findByRole("button", { name: "Docs" }))
    expect(shown()).toEqual([inMiddle("repo-map-doc", DOCS, ""), "sidebar repo-map docs"])
  })

  it("starts with the docs without host access", async () => {
    access.isHost = false
    await openMap()
    expect(shown()).toEqual([inMiddle("repo-map-doc", DOCS, ""), "sidebar repo-map docs"])
  })

  it("loads the search index with the first search only", async () => {
    api.readRepoMapSearchIndex.mockResolvedValue({ entries: [] })
    await openMap()
    renderSidebar()
    const search = await screen.findByLabelText("Search the map")
    expect(api.readRepoMapSearchIndex).not.toHaveBeenCalled()

    for (const query of ["one", "", "two"]) fireEvent.change(search, { target: { value: query } })
    expect(await screen.findByText("Nothing matches.")).toBeInTheDocument()
    expect(api.readRepoMapSearchIndex).toHaveBeenCalledTimes(1)
  })

  it("reads a page again once the map changed", async () => {
    const pageWith = (summary: string): DirectoryPage => ({
      kind: "directory", path: "src", state: "current", summary: null, interfaces: [],
      full: { overview: null, subdirectories: [], files: [{ path: "src/main.ts", status: { state: "current" }, summary }], entryPoints: [], importsFrom: [], importedBy: [] },
    })
    api.readRepoMapPage.mockResolvedValueOnce(pageWith("Old summary")).mockResolvedValue(pageWith("New summary"))
    const page = (isShown: boolean) => <RepoNodePage repository="changing" nodeId="src/" isShown={isShown} onOpen={() => {}} onOpenFile={() => {}} />
    const { rerender } = render(page(true))
    await waitFor(() => expect(document.body).toHaveTextContent("Old summary"))

    api.readRepoMapGraph.mockResolvedValue({ value: { ...GRAPH, viewsHash: "2" }, revision: null })
    rerender(page(false))
    rerender(page(true))
    await waitFor(() => expect(document.body).toHaveTextContent("New summary"))
  })

  it("names why the map could not be read", async () => {
    api.readRepoMapGraph.mockRejectedValue(new Error("No repository is named repo."))
    render(<RepoGraph repository="broken" selectedId={null} isShown onSelect={() => {}} />)
    expect(await screen.findByText(/No repository is named repo/)).toBeInTheDocument()
  })

  it("shows a directory's page as Markdown, whose lines open the nodes they name", async () => {
    const page: DirectoryPage = {
      kind: "directory", path: "src", state: "stale", summary: "Sources", interfaces: [],
      full: { overview: null, subdirectories: [], files: [{ path: "src/main.ts", status: { state: "current" }, summary: "Starts" }], entryPoints: [], importsFrom: ["lib"], importedBy: [] },
    }
    api.readRepoMapPage.mockResolvedValue(page)
    const onOpen = vi.fn()
    render(<RepoNodePage repository="repo" nodeId="src/" isShown onOpen={onOpen} onOpenFile={() => {}} />)
    const line = (text: string) => [...document.querySelectorAll(".line")].find((element) => element.textContent === text)!

    await waitFor(() => expect(line("- src/main.ts: Starts")).toBeDefined())
    fireEvent.click(line("- src/main.ts: Starts"))
    fireEvent.click(line("- lib/"))
    fireEvent.click(line("## Files"))
    expect(onOpen.mock.calls).toEqual([["src/main.ts"], ["lib/"]])
  })
})

describe("the repo map in several tabs", () => {
  beforeEach(() => {
    access.isHost = true
    api.fileRootTree.mockResolvedValue({ enabled: true, tree: [rootWith([DOCS_FOLDER])] })
    api.readRepoMapGraph.mockResolvedValue({ value: GRAPH, revision: null })
  })
  afterEach(() => {
    act(() => { leaveMode(); openViews.set([]) })
    frontTab.set(null)
  })
  const placesOf = (kind: string) => openViews.get().filter((view) => view.kind === kind).map(({ dockedIn }) => dockedIn).sort()
  const enterMap = async (tabId: string) => {
    act(() => { frontTab.set(tabId) })
    const { unmount } = render(<PiRepoLabel repo={REPO} />)
    fireEvent.click(await screen.findByRole("button", { name: "Explore repo" }))
    unmount()
  }

  it("shows the same repository in each of them", async () => {
    await enterMap("tab-1")
    act(() => openNodeInFront("src/main.ts"))
    await enterMap("tab-2")
    act(() => openNodeInFront("src/main.ts"))

    expect(placesOf("repo-map-graph")).toEqual(["tab-1", "tab-2"])
    expect(placesOf("repo-map-node")).toEqual(["tab-1", "tab-2"])
  })

  it("keeps the pages of other tabs and those taken out as windows when the front one changes its view", async () => {
    await enterMap("tab-1")
    act(() => openNodeInFront("src/"))
    act(() => { floatView(openViews.get().find(({ kind }) => kind === "repo-map-node")!.id) })
    act(() => openNodeInFront("src/main.ts"))
    await enterMap("tab-2")
    act(() => openNodeInFront("/"))
    const tool = openViews.get().find(({ kind }) => kind === "repo-map")!

    act(() => showRepoView(tool.id, REPO, "agents", DOCS))
    expect(placesOf("repo-map-node")).toEqual([null, "tab-1"])
  })

  function openNodeInFront(id: string) {
    openGraph(REPO)
    openNode(REPO, id)
  }
})

describe("RepoDocPage", () => {
  afterEach(() => { frontThread.set(null) })

  it("shows the first page, whose links open other pages in place and other files beside the chat", async () => {
    api.fileRootTree.mockResolvedValue({ enabled: true, tree: [rootWith([DOCS_FOLDER])] })
    api.loadFileViewerText.mockResolvedValue("[style](ui.md) and [manifest](../package.json)")
    const onOpen = vi.fn()
    const openFile = vi.fn()
    frontThread.set({ openFile } as unknown as ReturnType<typeof frontThread.get>)
    render(<RepoDocPage docsFolder={DOCS} page="" onOpen={onOpen} />)

    fireEvent.click(await screen.findByText("style"))
    fireEvent.click(screen.getByText("manifest"))
    expect(api.loadFileViewerText.mock.calls.at(-1)![0]).toBe(`${DOCS}/module-map.md`)
    expect(onOpen.mock.calls).toEqual([[`${DOCS}/ui.md`]])
    expect(openFile.mock.calls[0][0]).toBe(`${REPO}/package.json`)
  })

  it("reads the listing once for all pages picked after another", async () => {
    const guide = "/git/guide/.docs"
    api.fileRootTree.mockResolvedValue({ enabled: true, tree: [{ name: "guide", path: "/git/guide", mount: "/git/guide", type: "root", children: [folder(guide, [file(`${guide}/a.md`)])] }] })
    api.loadFileViewerText.mockResolvedValue("text of a page")
    api.fileRootTree.mockClear()
    const first = render(<RepoDocPage docsFolder={guide} page="" onOpen={() => {}} />)
    await screen.findByText("text of a page")
    first.unmount()

    render(<RepoDocPage docsFolder={guide} page={`${guide}/a.md`} onOpen={() => {}} />)
    await screen.findByText("text of a page")
    expect(api.fileRootTree).toHaveBeenCalledTimes(1)
  })

  it("says that a folder holds no page", async () => {
    const emptyDocs = "/git/bare/.docs"
    api.fileRootTree.mockResolvedValue({ enabled: true, tree: [{ name: "bare", path: "/git/bare", mount: "/git/bare", type: "root", children: [folder(emptyDocs, [])] }] })
    render(<RepoDocPage docsFolder={emptyDocs} page="" onOpen={() => {}} />)
    expect(await screen.findByText("The .docs folder holds no page.")).toBeInTheDocument()
  })
})

describe("PiRepoLabel", () => {
  it("stays a plain label without host access when the repository has no .docs", async () => {
    access.isHost = false
    api.fileRootTree.mockResolvedValue({ enabled: true, tree: [rootWith([file(`${REPO}/README.md`)])] })
    render(<PiRepoLabel repo={REPO} />)
    await waitFor(() => expect(api.fileRootTree).toHaveBeenCalled())
    await act(async () => {})
    expect(screen.queryByRole("button", { name: "Explore repo" })).toBeNull()
  })
})
