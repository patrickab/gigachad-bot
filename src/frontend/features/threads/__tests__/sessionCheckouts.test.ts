// Which checkout, folder and worktree a session is shown under.
import { describe, expect, it } from "vitest"
import { sessionRows, type PiRepository, type SessionRow } from "@/lib/client"
import type { ThreadSummary } from "@/lib/domain/threads"
import { piSessionFolder, piSessionPlace, piSessionRepository, piSessionsInside, piSessionWorktree } from "../sessionCheckouts"

const repositories = [
  { name: "proj", path: "/git/proj", worktrees_path: "/git/worktrees/proj" },
  { name: "proj-two", path: "/git/proj-two", worktrees_path: "/git/worktrees/proj-two" },
  { name: "tool", path: "/git/tool", worktrees_path: "/elsewhere/tool-trees" },
]

function row(threadId: string, cwd: string): SessionRow {
  const thread: ThreadSummary = {
    threadId, title: threadId, cwd, harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: "2026-01-01T00:00:00Z", updatedAt: "2026-01-01T00:00:00Z", status: "idle", archived: false, pinned: false, isReadOnly: false,
    parentThreadId: null, imported: null,
  }
  return sessionRows([thread])[0]!
}

describe("session checkouts", () => {
  it("puts a worktree session under its main checkout and names its branch", () => {
    const worktree = row("w", "/git/worktrees/proj/feat/src")
    expect(piSessionRepository(worktree, repositories)?.name).toBe("proj")
    expect(piSessionWorktree(worktree, repositories[0])).toBe("feat")
    expect(piSessionWorktree(row("m", "/git/proj"), repositories[0])).toBeNull()
    expect(piSessionRepository(row("x", "/git/proj-two"), repositories)?.name).toBe("proj-two")
  })

  it("finds worktrees only in the folder the checkout's entry names", () => {
    const named = row("named", "/elsewhere/tool-trees/feat/src")
    expect(piSessionRepository(named, repositories)?.name).toBe("tool")
    expect(piSessionWorktree(named, repositories[2])).toBe("feat")
    expect(piSessionFolder(named, repositories)).toBe("/git/tool")
    expect(piSessionRepository(row("beside", "/git/worktrees/tool/feat"), repositories)).toBeUndefined()
  })

  it("finds sessions in the checkout itself when an older server names no worktrees folder", () => {
    const older = [{ name: "proj", path: "/git/proj" }] as PiRepository[]
    expect(piSessionPlace(row("m", "/git/proj/src"), older)).toBe("proj")
    expect(piSessionRepository(row("w", "/git/worktrees/proj/feat"), older)).toBeUndefined()
    expect(piSessionFolder(row("w", "/git/worktrees/proj/feat"), older)).toBe("/git/worktrees/proj/feat")
  })

  it("shows a worktree session under its main checkout's path and never names a factory slot or reading folder", () => {
    const slot = row("s", "/git/worktrees/proj/slot-4")
    expect(piSessionFolder(slot, repositories)).toBe("/git/proj")
    expect(piSessionWorktree(slot, repositories[0])).toBeNull()
    expect(piSessionWorktree(row("r", "/git/worktrees/proj/read-3"), repositories[0])).toBeNull()
    expect(piSessionFolder(row("sub", "/git/proj/src"), repositories)).toBe("/git/proj/src")
  })

  it("picks the deepest checkout, so a home folder never shadows the repo inside it", () => {
    const nested = [
      { name: "home", path: "/home/u", worktrees_path: "/home/worktrees/u" },
      { name: "proj", path: "/home/u/git/proj", worktrees_path: "/home/u/git/worktrees/proj" },
    ]
    expect(piSessionRepository(row("n", "/home/u/git/proj/src"), nested)?.name).toBe("proj")
    expect(piSessionRepository(row("h", "/home/u/notes"), nested)?.name).toBe("home")
  })

  it("names a session's place by its checkout and worktree, else by its folder", () => {
    expect(piSessionPlace(row("w", "/git/worktrees/proj/feat"), repositories)).toBe("proj · feat")
    expect(piSessionPlace(row("s", "/git/worktrees/proj/slot-3"), repositories)).toBe("proj")
    expect(piSessionPlace(row("o", "/home/me/notes"), repositories)).toBe("~/notes")
  })

  it("lists a directory's sessions, worktrees included", () => {
    const rows = [row("main", "/git/proj/src"), row("tree", "/git/worktrees/proj/feat"), row("two", "/git/proj-two"), row("home", "/home/me")]
    expect(piSessionsInside(rows, "/git/proj", repositories).map((session) => session.key)).toEqual(["main", "tree"])
  })
})
