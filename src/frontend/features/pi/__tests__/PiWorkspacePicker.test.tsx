import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { resetResources, sessionRows, type PiRepository, type SessionRow } from "@/lib/client"
import type { ThreadSummary } from "@/lib/domain/threads"
import { piStartDirectories, PiWorkspacePicker } from "../PiWorkspacePicker"

const pi = vi.hoisted(() => ({
  repositories: [] as PiRepository[],
  mounts: [] as string[],
  hostAccess: true,
}))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useHostAccess: () => pi.hostAccess,
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fileRootPaths: async () => pi.mounts,
  fetchPiRepositories: async () => pi.repositories,
  fetchThreads: async () => [],
}))
/** A socket that never opens: the lists are read over HTTP only. */
vi.stubGlobal("WebSocket", class { static OPEN = 1; readyState = 0; send() {} close() {} })

const HOUR = 60 * 60 * 1000

function threadRow(threadId: string, cwd: string, ageMs: number): SessionRow {
  const at = new Date(Date.now() - ageMs).toISOString()
  const thread: ThreadSummary = {
    threadId, title: threadId, cwd, harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: at, updatedAt: at, status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null,
  }
  return sessionRows([thread])[0]!
}

const REPOSITORIES: PiRepository[] = [
  { name: "alpha", path: "/home/u/git/alpha", worktrees_path: "/home/u/git/worktrees/alpha" },
  { name: "beta", path: "/home/u/git/beta", worktrees_path: "/home/u/git/worktrees/beta" },
  { name: "gamma", path: "/home/u/git/gamma", worktrees_path: "/home/u/git/worktrees/gamma" },
]

afterEach(() => {
  cleanup()
  pi.repositories = []
  pi.mounts = []
  pi.hostAccess = true
  resetResources()
})

/** The picker opened by its trigger, once its file mounts are read. */
async function openPicker(folder: string | null = null, onChange = vi.fn(), onOpenThread = vi.fn()) {
  render(<PiWorkspacePicker folder={folder} onChange={onChange} onOpenThread={onOpenThread} />)
  await act(async () => fireEvent.click(screen.getByRole("button", { name: `Project: ${folder === null ? "none" : folder.split("/").at(-1)}` })))
  return onChange
}

describe("piStartDirectories", () => {
  it("orders checkouts and mounts by their newest session, worktrees counting for their checkout, the unused ones by name", () => {
    const sessions = [
      threadRow("old", "/home/u/git/gamma", 5 * HOUR),
      threadRow("new", "/home/u/git/worktrees/beta/feature", HOUR),
      threadRow("mounted", "/mnt/notes/sub", 3 * HOUR),
      threadRow("older", "/home/u/git/gamma/src", 9 * HOUR),
    ]
    const directories = piStartDirectories(REPOSITORIES, ["/mnt/notes/", "/home/u/git/alpha"], sessions)
    expect(directories.map((directory) => [directory.label, directory.latest?.title ?? null])).toEqual([
      ["beta", "new"], ["notes", "mounted"], ["gamma", "old"], ["alpha", null],
    ])
    expect(directories.map((directory) => directory.path)).toEqual(["/home/u/git/beta", "/mnt/notes", "/home/u/git/gamma", "/home/u/git/alpha"])
  })
})

describe("PiWorkspacePicker", () => {
  it("hands the picked checkout's path to the caller, None clears it", async () => {
    pi.repositories = REPOSITORIES
    const onChange = await openPicker()
    await waitFor(() => expect(screen.getByRole("option", { name: /Not yet used/ })).toBeInTheDocument())
    fireEvent.click(screen.getByRole("option", { name: /Not yet used/ }))
    fireEvent.click(screen.getByRole("option", { name: "beta" }))
    expect(onChange).toHaveBeenLastCalledWith("/home/u/git/beta")

    cleanup()
    const cleared = await openPicker("/home/u/git/beta")
    fireEvent.click(screen.getByRole("option", { name: "None" }))
    expect(cleared).toHaveBeenLastCalledWith(null)
  })

  it("offers a mount that is no known repository", async () => {
    pi.repositories = REPOSITORIES
    pi.mounts = ["/mnt/notes"]
    const onChange = await openPicker()
    fireEvent.click(await screen.findByRole("option", { name: /Not yet used/ }))
    fireEvent.click(await screen.findByRole("option", { name: "notes" }))
    expect(onChange).toHaveBeenLastCalledWith("/mnt/notes")
  })

  it("is hidden without host access", () => {
    pi.hostAccess = false
    render(<PiWorkspacePicker folder={null} onChange={vi.fn()} onOpenThread={vi.fn()} />)
    expect(screen.queryByRole("button", { name: "Project: none" })).toBeNull()
  })
})
