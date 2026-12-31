// The worktree chosen per mount: remembered over a reload, why a mount's worktrees could not be read, which lists are read again,
// and the questions after removing one.
import { beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, renderHook, screen } from "@testing-library/react"
import { FileTree } from "@/components/ui/file-tree/FileTree"
import { useCodeMounts } from "@/features/navigation/useCodeMounts"
import { useWorktrees } from "@/features/navigation/useWorktrees"
import { ApiError, revalidateMounts } from "@/lib/client"
import type { ProjectListItem } from "@/lib/domain/projects"

const api = vi.hoisted(() => ({
  fetchWorktrees: vi.fn(), fileRootTree: vi.fn(), fetchRootDiffFiles: vi.fn(async () => ({ files: [] })),
  removeWorktree: vi.fn(), deleteWorktreeBranch: vi.fn(),
}))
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
  api.removeWorktree.mockReset()
  api.deleteWorktreeBranch.mockReset()
  front.tabId = "first"
})

/** The active worktrees of the first render with `stored` as the stored selection, as on load: no mount known yet. */
function firstActiveWorktrees(stored: Record<string, string>): string[] {
  localStorage.setItem("active_worktrees", JSON.stringify(stored))
  const renders: string[][] = []
  renderHook(() => renders.push(useWorktrees([], () => false).activeWorktrees))
  return renders[0]
}

function MountRow({ mount, otherMounts = [] }: { mount: string; otherMounts?: string[] }) {
  const folder = useWorktrees([mount, ...otherMounts], () => true).folder(mount)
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

const BRANCH_QUESTION = "Delete branch feature?"
const rowNames = () => ["main", "feature", "last"].filter((name) => screen.queryByRole("button", { name }))
  .sort((left, right) => screen.getByRole("button", { name: left }).compareDocumentPosition(screen.getByRole("button", { name: right })) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1)
const click = (name: string) => act(async () => { fireEvent.click(screen.getByRole("button", { name })) })
const readListsAgain = () => act(async () => revalidateMounts())

/** The clone "/repo" with the worktrees "feature", selected or a mount of its own, and "last", a mount of its own. */
async function renderClone({ isSelected }: { isSelected: boolean }) {
  const worktree = (path: string, branch: string) => ({ path, branch, is_main: path === "/repo", changed_files: 0, ahead: 0, behind: 0 })
  let worktrees = [worktree("/repo", "main"), worktree("/wt/feature", "feature"), worktree("/wt/last", "last")]
  api.fetchWorktrees.mockImplementation(async (mount: string) => ({ ...listOn("main"), is_clone: mount === "/repo", worktrees }))
  const dropFeature = () => { worktrees = worktrees.filter(({ branch }) => branch !== "feature") }
  api.removeWorktree.mockImplementation(async () => dropFeature())
  if (isSelected) localStorage.setItem("active_worktrees", JSON.stringify({ "/repo": "/wt/feature" }))
  render(<MountRow mount="/repo" otherMounts={isSelected ? ["/wt/last"] : ["/wt/feature", "/wt/last"]} />)
  await screen.findByRole("button", { name: "feature" })
  return { dropFeature }
}

describe.each([
  ["the selected worktree, no mount of its own", { isSelected: true }],
  ["a worktree that is a mount of its own", { isSelected: false }],
])("after removing %s", (_case, options) => {
  it("the branch question stays in place while lists without it arrive, and No leaves nothing but the branch", async () => {
    await renderClone(options)
    await click("Delete feature")
    const question = screen.getByRole("group", { name: BRANCH_QUESTION })
    const no = screen.getByRole("button", { name: "No" })
    no.focus()
    await readListsAgain()

    expect(screen.getByRole("group", { name: BRANCH_QUESTION })).toBe(question)
    expect(no).toHaveFocus()
    expect(rowNames()).toEqual(["main", "feature", "last"])
    expect(screen.queryByRole("button", { name: "Delete feature" })).not.toBeInTheDocument()
    await click("feature")
    expect(screen.getByRole("button", { name: "main" })).toHaveAttribute("aria-current", "page")

    await click("No")
    await vi.waitFor(() => expect(rowNames()).toEqual(["main", "last"]))
    expect(api.deleteWorktreeBranch).not.toHaveBeenCalled()
  })

  it("the branch question shows while the list is still being read again", async () => {
    await renderClone(options)
    api.fetchWorktrees.mockReturnValue(Promise.withResolvers<never>().promise)
    await click("Delete feature")
    expect(screen.getByRole("group", { name: BRANCH_QUESTION })).toBeVisible()
  })

  it("an unmerged branch is deleted only after the second Yes", async () => {
    await renderClone(options)
    api.deleteWorktreeBranch.mockRejectedValueOnce(new ApiError("not fully merged", 409))
    await click("Delete feature")
    await readListsAgain()
    expect(api.deleteWorktreeBranch).not.toHaveBeenCalled()

    await click("Yes")
    await readListsAgain()
    expect(screen.getByRole("group", { name: "Branch has unmerged commits. Delete anyway?" })).toHaveFocus()
    expect(api.deleteWorktreeBranch.mock.calls).toEqual([["/repo", "feature", false]])

    await click("Yes")
    expect(api.deleteWorktreeBranch).toHaveBeenLastCalledWith("/repo", "feature", true)
    await vi.waitFor(() => expect(rowNames()).toEqual(["main", "last"]))
  })

  it("a list without it that arrives before the removal answered keeps its row, and a failure stays until dismissed", async () => {
    const { dropFeature } = await renderClone(options)
    const removal = Promise.withResolvers<void>()
    api.removeWorktree.mockReturnValueOnce(removal.promise)
    await click("Delete feature")
    dropFeature()
    await readListsAgain()
    expect(screen.getByText("Removing…")).toBeInTheDocument()

    await act(async () => removal.reject(new Error("connection lost")))
    expect(screen.getByRole("alert")).toHaveTextContent("connection lost")
    await click("Dismiss")
    await vi.waitFor(() => expect(rowNames()).toEqual(["main", "last"]))
  })
})

it("a removed worktree cannot be selected or removed again while the list that lacks it is still being read", async () => {
  await renderClone({ isSelected: false })
  api.fetchWorktrees.mockReturnValue(Promise.withResolvers<never>().promise)
  await click("Delete feature")
  await click("No")

  expect(screen.queryByRole("button", { name: "Delete feature" })).not.toBeInTheDocument()
  await click("feature")
  expect(screen.getByRole("button", { name: "main" })).toHaveAttribute("aria-current", "page")
})
