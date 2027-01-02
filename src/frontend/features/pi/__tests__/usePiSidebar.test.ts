// Tests which agent sessions the sidebar lists where, and what archiving or deleting one in a session list does.
import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { stubFakeSocket } from "@/__tests__/fakeSocket"
import { threadSummary } from "@/__tests__/threadFixtures"
import type { FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { threadItem, type Tab, type WorkspaceItem } from "@/contexts/TabContext"
import type { ThreadSummary } from "@/lib/domain/threads"
import { isInside } from "@/lib/paths"
import { piSessionRepository } from "@/features/threads/sessionCheckouts"
import { sessionRows, type PiRepository, type SessionRow } from "@/lib/client"
import { unmountedPiWorkspaces, usePiSidebar, useSessionRemoval } from "../usePiSidebar"

const front = { item: null as WorkspaceItem | null }
const readFront = () => ({ tab: { workspaceItem: front.item } as Tab, dropItem: () => { front.item = null } })
const backend = vi.hoisted(() => ({
  threads: [] as ThreadSummary[],
  repositories: [] as PiRepository[],
  remove: vi.fn<(threadId: string) => Promise<void>>(),
  archive: vi.fn<(threadId: string, archived: boolean) => Promise<void>>(),
}))
vi.mock("@/lib/paths", async (importOriginal) => {
  const paths = await importOriginal<typeof import("@/lib/paths")>()
  return { ...paths, isInside: vi.fn(paths.isInside) }
})
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchThreads: async () => backend.threads,
  fetchPiRepositories: async () => backend.repositories,
  readUnmergedThreads: async () => [],
  archiveThread: (threadId: string, archived: boolean) => backend.archive(threadId, archived),
  deleteThread: async (threadId: string) => {
    await backend.remove(threadId)
    backend.threads = backend.threads.filter((listed) => listed.threadId !== threadId)
  },
}))
// The socket never opens: the lists are read over HTTP only
stubFakeSocket()

afterEach(() => {
  backend.threads = []
  backend.repositories = []
  backend.remove.mockReset()
  backend.archive.mockReset()
  front.item = null
})

const repositories = ["proj", "proj-two", "tool"].map((name) => ({ name, path: `/git/${name}`, worktrees_path: `/git/worktrees/${name}` }))

function thread(threadId: string, cwd: string, extra: Partial<ThreadSummary> = {}): ThreadSummary {
  return threadSummary(threadId, { title: threadId, cwd, ...extra })
}

function row(threadId: string, cwd: string, extra: Partial<ThreadSummary> = {}): SessionRow {
  return sessionRows([thread(threadId, cwd, extra)])[0]!
}

describe("deleting a session from the sidebar", () => {
  const shown = thread("shown", "/git/proj")
  const other = thread("other", "/git/proj")

  /** The sidebar with `shown` in the front tab, once both sessions are listed. */
  async function renderSidebar() {
    backend.repositories = repositories
    backend.threads = [shown, other]
    front.item = threadItem(shown, null)
    const { result, rerender } = renderHook(() => usePiSidebar({ readFront }))
    const sessions = () => result.current.directoryCode("/git/proj", "proj", null).children ?? []
    await waitFor(() => expect(sessions()).toHaveLength(2))
    const remove = (label: string) => act(async () => { sessions().find((item) => item.label === label)!.onDelete!() })
    return { labels: () => sessions().map((item) => item.label), remove, rerender }
  }

  it("sends the front tab that shows it to the start page", async () => {
    const { labels, remove } = await renderSidebar()
    await remove("shown")
    await waitFor(() => expect(front.item).toBeNull())
    expect(labels()).toEqual(["other"])
  })

  it("keeps a session the user opened in the tab while the delete ran", async () => {
    const deletion = Promise.withResolvers<void>()
    backend.remove.mockReturnValue(deletion.promise)
    const { labels, remove, rerender } = await renderSidebar()
    await remove("shown")
    await waitFor(() => expect(backend.remove).toHaveBeenCalledWith("shown"))

    front.item = threadItem(other, null)
    rerender()
    await act(async () => { deletion.resolve() })
    await waitFor(() => expect(backend.threads).toEqual([other]))
    expect(labels()).toEqual(["other"])
    expect(front.item).toEqual(threadItem(other, null))
  })

  it("keeps the tab and the row when the delete fails", async () => {
    backend.remove.mockRejectedValue(new Error("no backend"))
    const { labels, remove } = await renderSidebar()
    await remove("shown")
    await waitFor(() => expect(backend.remove).toHaveBeenCalled())
    await waitFor(() => expect(labels()).toContain("shown"))
    expect(front.item).toEqual(threadItem(shown, null))
  })
})

it("keeps a session the user opened in the tab while an archive ran", async () => {
  const archival = Promise.withResolvers<void>()
  backend.archive.mockReturnValue(archival.promise)
  const shown = row("shown", "/git/proj")
  const opened = threadItem(thread("other", "/git/proj"), null)
  front.item = threadItem(shown.thread, null)
  const { result } = renderHook(() => useSessionRemoval(readFront))
  let removal: Promise<void> | undefined
  act(() => { removal = result.current.remove(shown, "archive") })
  await waitFor(() => expect(backend.archive).toHaveBeenCalledWith("shown", true))

  front.item = opened
  await act(async () => {
    archival.resolve()
    await removal
  })
  expect(front.item).toEqual(opened)
})

it("opens another session on a press, not the one in front", async () => {
  backend.repositories = repositories
  backend.threads = [thread("shown", "/git/proj"), thread("other", "/git/proj")]
  front.item = threadItem(backend.threads[0]!, null)
  const onOpen = vi.fn()
  const { result } = renderHook(() => usePiSidebar({ readFront, onOpen }))
  const sessions = () => result.current.directoryCode("/git/proj", "proj", null).children ?? []
  await waitFor(() => expect(sessions()).toHaveLength(2))
  const press = (label: string) => act(async () => { sessions().find((item) => item.label === label)!.onSelect!() })

  await press("shown")
  expect(onOpen).not.toHaveBeenCalled()
  await press("other")
  expect(onOpen).toHaveBeenCalledOnce()
})

describe("Pi sidebar grouping", () => {
  it("lists checkouts outside every mount with their sessions", () => {
    const rows = [row("main", "/git/proj/src"), row("two", "/git/proj-two"), row("tool", "/git/tool"), row("home", "/home/me")]
    expect(unmountedPiWorkspaces(rows, (session) => piSessionRepository(session, repositories), ["/git/proj"])).toEqual([
      { path: "/git/proj-two", label: "proj-two", sessions: [rows[1]] },
      { path: "/git/tool", label: "tool", sessions: [rows[2]] },
    ])
  })

  it("nests forks under their parent, newest first, and keeps orphans as roots", async () => {
    backend.repositories = repositories
    backend.threads = [
      thread("parent", "/git/proj", { updatedAt: "2026-01-02T00:00:00Z" }),
      thread("fork", "/git/proj", { parentThreadId: "parent" }),
      thread("orphan", "/git/proj", { parentThreadId: "gone", updatedAt: "2026-01-03T00:00:00Z" }),
    ]
    const { result } = renderHook(() => usePiSidebar({ readFront }))
    const childrenOf = () => result.current.directoryCode("/git/proj", "proj", null).children ?? []
    await waitFor(() => expect(childrenOf()).toHaveLength(2))
    const tree = (items: FileTreeItem<string>[]): unknown[] => items.map((item) => [item.label, tree(item.children ?? [])])
    expect(tree(childrenOf())).toEqual([["orphan", []], ["parent", [["fork", []]]]])
  })

  it("leaves archived sessions out of the Sessions folders", async () => {
    backend.repositories = repositories
    backend.threads = [thread("kept", "/git/proj"), thread("gone", "/git/proj", { archived: true })]
    const { result } = renderHook(() => usePiSidebar({ readFront }))
    const labels = () => result.current.directoryCode("/git/proj", "proj", null).children?.map((item) => item.label)
    await waitFor(() => expect(labels()).toContain("kept"))
    expect(labels()).toEqual(["kept"])
  })

  it("resolves each session's checkout once per list refresh, not once per directory", async () => {
    backend.repositories = repositories
    backend.threads = Array.from({ length: 50 }, (_, index) => thread(`s${index}`, `/git/proj/${"abcd"[index % 4]}`))
    const directories = ["/git/proj", "/git/proj/a", "/git/proj/b", "/git/proj/c", "/git/proj/d"]
    const { result } = renderHook(() => usePiSidebar({ readFront }))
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
