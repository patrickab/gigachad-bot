// The worktree chosen per mount: remembered over a reload, and why a mount's worktrees could not be read.
import { describe, expect, it, vi } from "vitest"
import { render, renderHook, screen } from "@testing-library/react"
import { FileTree } from "@/components/ui/file-tree/FileTree"
import { useWorktrees } from "@/features/navigation/useWorktrees"

const api = vi.hoisted(() => ({ fetchWorktrees: vi.fn() }))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))
vi.mock("@/lib/client/streams/changes", () => ({ subscribeToChanges: () => () => {}, syncCursorReady: async () => {} }))

/** The active worktrees of the first render with `stored` as the stored selection, as on load: no mount known yet. */
function firstActiveWorktrees(stored: Record<string, string>): string[] {
  localStorage.setItem("active_worktrees", JSON.stringify(stored))
  const renders: string[][] = []
  renderHook(() => renders.push(useWorktrees([]).activeWorktrees))
  return renders[0]
}

function MountRow({ mount }: { mount: string }) {
  const folder = useWorktrees([mount]).folder(mount)
  const controller = { isExpanded: () => true, toggleBranch: () => {}, expand: () => {}, set: () => {} }
  return <FileTree label="Mounts" controller={controller}
    items={[{ id: mount, label: "repo", type: "folder", sections: folder ? [folder] : [], children: [] }]} />
}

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
