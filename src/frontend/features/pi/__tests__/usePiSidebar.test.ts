import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { FileTreeItem } from "@/components/ui/file-tree/FileTree"
import type { ThreadSummary } from "@/lib/domain/threads"
import { isInside } from "@/lib/paths"
import { resetResources, sessionRows, type SessionRow } from "@/lib/client"
import { piSessionFolder, piSessionRepository, piSessionsInside, piSessionWorktree, unmountedPiWorkspaces, usePiSidebar } from "../usePiSidebar"

vi.mock("@/contexts/TabContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/TabContext")>(),
  useTab: () => ({ tab: { workspaceItem: null } }),
}))
const backend = vi.hoisted(() => ({ threads: [] as ThreadSummary[], repositories: [] as { name: string; path: string }[] }))
vi.mock("@/lib/paths", async (importOriginal) => {
  const paths = await importOriginal<typeof import("@/lib/paths")>()
  return { ...paths, isInside: vi.fn(paths.isInside) }
})
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchThreads: async () => backend.threads,
  fetchPiRepositories: async () => backend.repositories,
}))
/** A socket that never opens: the lists are read over HTTP only. */
vi.stubGlobal("WebSocket", class { static OPEN = 1; readyState = 0; send() {} close() {} })

afterEach(() => {
  resetResources()
  backend.threads = []
  backend.repositories = []
})

const repositories = [{ name: "proj", path: "/git/proj" }, { name: "proj-two", path: "/git/proj-two" }, { name: "tool", path: "/git/tool" }]

function thread(threadId: string, cwd: string, extra: Partial<ThreadSummary> = {}): ThreadSummary {
  return {
    threadId, title: threadId, cwd, harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: "2026-01-01T00:00:00Z", updatedAt: "2026-01-01T00:00:00Z", status: "idle", archived: false, pinned: false, isReadOnly: false,
    parentThreadId: null, imported: null, ...extra,
  }
}

function row(threadId: string, cwd: string, extra: Partial<ThreadSummary> = {}): SessionRow {
  return sessionRows([thread(threadId, cwd, extra)])[0]!
}

describe("Pi sidebar grouping", () => {
  it("puts a worktree session under its main checkout and names its branch", () => {
    const worktree = row("w", "/git/worktrees/proj/feat/src")
    expect(piSessionRepository(worktree, repositories)?.name).toBe("proj")
    expect(piSessionWorktree(worktree, repositories[0])).toBe("feat")
    expect(piSessionWorktree(row("m", "/git/proj"), repositories[0])).toBeNull()
    expect(piSessionRepository(row("x", "/git/proj-two"), repositories)?.name).toBe("proj-two")
  })

  it("shows a worktree session under its main checkout's path and never names a factory slot or reading folder", () => {
    const slot = row("s", "/git/worktrees/proj/slot-4")
    expect(piSessionFolder(slot, repositories)).toBe("/git/proj")
    expect(piSessionWorktree(slot, repositories[0])).toBeNull()
    expect(piSessionWorktree(row("r", "/git/worktrees/proj/read-3"), repositories[0])).toBeNull()
    expect(piSessionFolder(row("sub", "/git/proj/src"), repositories)).toBe("/git/proj/src")
  })

  it("picks the deepest checkout, so a home folder never shadows the repo inside it", () => {
    const nested = [{ name: "home", path: "/home/u" }, { name: "proj", path: "/home/u/git/proj" }]
    expect(piSessionRepository(row("n", "/home/u/git/proj/src"), nested)?.name).toBe("proj")
    expect(piSessionRepository(row("h", "/home/u/notes"), nested)?.name).toBe("home")
  })

  it("lists a directory's sessions, worktrees included, and checkouts outside every mount with theirs", () => {
    const rows = [
      row("main", "/git/proj/src"), row("tree", "/git/worktrees/proj/feat"), row("two", "/git/proj-two"),
      row("tool", "/git/tool"), row("home", "/home/me"),
    ]
    expect(piSessionsInside(rows, "/git/proj", repositories).map((session) => session.key)).toEqual(["main", "tree"])
    expect(unmountedPiWorkspaces(rows, (session) => piSessionRepository(session, repositories), ["/git/proj"])).toEqual([
      { path: "/git/proj-two", label: "proj-two", sessions: [rows[2]] },
      { path: "/git/tool", label: "tool", sessions: [rows[3]] },
    ])
  })

  it("nests forks under their parent, newest first, and keeps orphans as roots", async () => {
    backend.repositories = repositories
    backend.threads = [
      thread("parent", "/git/proj", { updatedAt: "2026-01-02T00:00:00Z" }),
      thread("fork", "/git/proj", { parentThreadId: "parent" }),
      thread("orphan", "/git/proj", { parentThreadId: "gone", updatedAt: "2026-01-03T00:00:00Z" }),
    ]
    const { result } = renderHook(() => usePiSidebar({}))
    const childrenOf = () => result.current.directoryCode("/git/proj", "proj", null).children ?? []
    await waitFor(() => expect(childrenOf()).toHaveLength(2))
    const tree = (items: FileTreeItem<string>[]): unknown[] => items.map((item) => [item.label, tree(item.children ?? [])])
    expect(tree(childrenOf())).toEqual([["orphan", []], ["parent", [["fork", []]]]])
  })

  it("leaves archived sessions out of the Sessions folders", async () => {
    backend.repositories = repositories
    backend.threads = [thread("kept", "/git/proj"), thread("gone", "/git/proj", { archived: true })]
    const { result } = renderHook(() => usePiSidebar({}))
    const labels = () => result.current.directoryCode("/git/proj", "proj", null).children?.map((item) => item.label)
    await waitFor(() => expect(labels()).toContain("kept"))
    expect(labels()).toEqual(["kept"])
  })

  it("resolves each session's checkout once per list refresh, not once per directory", async () => {
    backend.repositories = repositories
    backend.threads = Array.from({ length: 50 }, (_, index) => thread(`s${index}`, `/git/proj/${"abcd"[index % 4]}`))
    const directories = ["/git/proj", "/git/proj/a", "/git/proj/b", "/git/proj/c", "/git/proj/d"]
    const { result } = renderHook(() => usePiSidebar({}))
    await waitFor(() => expect(result.current.directoryCode("/git/proj", "proj", null).children).toHaveLength(50))
    vi.mocked(isInside).mockClear()
    backend.threads = Array.from({ length: 50 }, (_, index) => thread(`r${index}`, `/git/proj/${"abcd"[index % 4]}`))
    act(() => window.dispatchEvent(new Event("focus")))
    await waitFor(() => expect(result.current.directoryCode("/git/proj", "proj", null).children?.[0]?.label).toMatch(/^r/))
    for (const directory of directories) result.current.directoryCode(directory, "proj", null)
    const resolutions = vi.mocked(isInside).mock.calls.filter(([path, root]) => path !== root && root === "/git/proj").length
    expect(resolutions).toBe(50)
  })
})
