// The worktrees a mount tree request names on load, before any mount is known.
import { afterEach, describe, expect, it, vi } from "vitest"
import { renderHook } from "@testing-library/react"

vi.mock("@/lib/client/api", () => ({}))

import { useWorktrees } from "@/features/navigation/useWorktrees"

/** The active worktrees of the first render with `stored` as `localStorage`'s selection, as on load: no mount known yet. */
function firstActiveWorktrees(stored: Record<string, string>): string[] {
  vi.stubGlobal("localStorage", { getItem: () => JSON.stringify(stored) })
  const renders: string[][] = []
  renderHook(() => renders.push(useWorktrees([]).activeWorktrees))
  return renders[0]
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe("useWorktrees", () => {
  it.each<[string, Record<string, string>, string[]]>([
    ["the stored worktree", { "/repo": "/repo-worktree" }, ["/repo-worktree"]],
    ["the mount itself without a selection", {}, []],
  ])("answers %s on the first render", (_case, stored, expected) => {
    expect(firstActiveWorktrees(stored)).toEqual(expected)
  })
})
