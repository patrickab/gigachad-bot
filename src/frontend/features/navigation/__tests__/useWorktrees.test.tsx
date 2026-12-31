// The worktree chosen per mount: remembered over a reload, why a mount's worktrees could not be read, and which lists are read again.
import { beforeEach, describe, expect, it, vi } from "vitest"
import { act, render, renderHook, screen } from "@testing-library/react"
import { FileTree } from "@/components/ui/file-tree/FileTree"
import { useCodeMounts } from "@/features/navigation/useCodeMounts"
import { useWorktrees } from "@/features/navigation/useWorktrees"
import type { ProjectListItem } from "@/lib/domain/projects"

const api = vi.hoisted(() => ({ fetchWorktrees: vi.fn(), fileRootTree: vi.fn(), fetchRootDiffFiles: vi.fn(async () => ({ files: [] })) }))
const front = vi.hoisted(() => ({ tabId: "first" }))
const watch = vi.hoisted(() => ({ report: null as ((checkout: string) => void) | null }))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))
vi.mock("@/lib/client/streams/changes", () => ({ subscribeToChanges: () => () => {}, syncCursorReady: async () => {} }))
vi.mock("@/lib/client/streams/fileWatch", () => ({
  watchFiles: () => () => {},
  watchCheckouts: (_checkouts: string[], onChange: (checkout: string) => void, listeners?: object) => {
    // The git marks pass listeners, the worktree lists none
    if (!listeners) watch.report = onChange
    return () => {}
  },
}))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({ ...await importOriginal<typeof import("@/contexts/SettingsContext")>(), useHostAccess: () => true }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({ ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabId: () => front.tabId }))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => ({ schedule: () => {}, pending: () => false }) }))
vi.mock("@/features/pi/usePiSidebar", () => ({ usePiSidebar: () => ({ unmountedWorkspaces: () => [] }) }))
vi.mock("@/features/threads/sessionCheckouts", () => ({ usePiRepositories: () => [] }))

beforeEach(() => {
  localStorage.clear()
  api.fetchWorktrees.mockReset()
  front.tabId = "first"
})

/** The active worktrees of the first render with `stored` as the stored selection, as on load: no mount known yet. */
function firstActiveWorktrees(stored: Record<string, string>): string[] {
  localStorage.setItem("active_worktrees", JSON.stringify(stored))
  const renders: string[][] = []
  renderHook(() => renders.push(useWorktrees([], () => false).activeWorktrees))
  return renders[0]
}

function MountRow({ mount }: { mount: string }) {
  const folder = useWorktrees([mount], () => true).folder(mount)
  const controller = { isExpanded: () => true, toggleBranch: () => {}, expand: () => {}, set: () => {} }
  return <FileTree label="Mounts" controller={controller}
    items={[{ id: mount, label: "repo", type: "folder", sections: folder ? [folder] : [], children: [] }]} />
}

const PROJECT = { slug: "linked", name: "Linked", folder: "/linked", archived: false } as ProjectListItem
const NO_FOLDERS: ReadonlySet<string> = new Set()

const listOn = (branch: string) => ({
  is_clone: true, default_base: null, default_branch: branch, branches: [branch],
  worktrees: [{ path: "/any", branch, is_main: true, changed_files: 0, ahead: 0, behind: 0 }],
})

/** The code folders "/linked", shown in the row of a project, and "/own", each on the branch "old" at first. */
async function renderMounts({ openRows, archived = [], showsSessions = true }: { openRows: string[]; archived?: string[]; showsSessions?: boolean }) {
  localStorage.setItem("archived_code_directories", JSON.stringify(archived))
  api.fileRootTree.mockResolvedValue({ tree: ["/linked", "/own"].map((path) => ({ path, mount: path, name: path.slice(1), type: "folder", children: [] })) })
  api.fetchWorktrees.mockResolvedValue(listOn("old"))
  const view = renderHook((rows: string[]) => useCodeMounts({
    expandedFolders: NO_FOLDERS, isExpanded: (id) => rows.includes(id), projects: [PROJECT], onItemOpen: () => {}, showsSessions,
  }), { initialProps: openRows })
  await act(async () => {})
  return {
    ...view,
    branchOf: (mount: string) => view.result.current.folder(mount)?.children?.[0]?.label,
    switchTab: (rows: string[]) => act(async () => { front.tabId += "+"; view.rerender(rows) }),
    openRows: (rows: string[]) => act(async () => view.rerender(rows)),
  }
}

const readMounts = () => api.fetchWorktrees.mock.calls.map(([mount]) => mount)

describe("the worktree lists of the code folders", () => {
  it("are all there once the sidebar opened, whatever row is open", async () => {
    const { branchOf } = await renderMounts({ openRows: [] })
    expect(["/linked", "/own"].map(branchOf)).toEqual(["old", "old"])
  })

  it.each<[string, Parameters<typeof renderMounts>[0], string[]]>([
    ["no open row", { openRows: [] }, []],
    ["the open row of a project", { openRows: ["linked"] }, ["/linked"]],
    ["the open row of a mount", { openRows: ["/own"] }, ["/own"]],
    ["the path of a mount that a project's closed row shows", { openRows: ["/linked"] }, []],
    ["an archived mount", { openRows: ["linked", "/own"], archived: ["/own"] }, ["/linked"]],
    ["sessions not shown", { openRows: ["linked", "/own"], showsSessions: false }, []],
  ])("are read again on a tab change only where they show: %s", async (_case, options, expected) => {
    const { switchTab } = await renderMounts(options)
    api.fetchWorktrees.mockClear()
    await switchTab(options.openRows)
    expect(readMounts()).toEqual(expected)
  })

  it("show the held list at once when a row opens, then the new one, and are not read again without a change", async () => {
    const { branchOf, openRows } = await renderMounts({ openRows: [] })
    api.fetchWorktrees.mockClear()
    await act(async () => watch.report!("/own"))
    expect(readMounts()).toEqual([])

    const answer = Promise.withResolvers<ReturnType<typeof listOn>>()
    api.fetchWorktrees.mockReturnValueOnce(answer.promise)
    await openRows(["/own"])
    expect(branchOf("/own")).toBe("old")
    await act(async () => answer.resolve(listOn("new")))
    expect(branchOf("/own")).toBe("new")

    await openRows([])
    await openRows(["/own", "linked"])
    expect(readMounts()).toEqual(["/own"])
  })
})

describe("useWorktrees", () => {
  it.each<[string, Record<string, string>, string[]]>([
    ["the stored worktree", { "/repo": "/repo-worktree" }, ["/repo-worktree"]],
    ["the mount itself without a selection", {}, []],
  ])("answers %s on the first render", (_case, stored, expected) => {
    expect(firstActiveWorktrees(stored)).toEqual(expected)
  })

  it("shows why the worktrees of a mount could not be read", async () => {
    api.fetchWorktrees.mockRejectedValue(new Error("git is not installed"))
    render(<MountRow mount="/repo" />)
    expect(await screen.findByRole("alert")).toHaveTextContent("git is not installed")
  })
})
