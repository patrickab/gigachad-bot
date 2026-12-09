// Tests of lib/domain/brainstorm.ts: the plan store name and the live-refresh predicate.
import { describe, expect, it } from "vitest"
import { concernsBrainstorm, planStore } from "@/lib/domain/brainstorm"

describe("planStore", () => {
  it("names the plan store by the repository's directory", () => {
    expect(planStore({ repo: "/home/u/git/repo", store: "repo/brainstorm" }, "backlog")).toBe("repo/backlog")
  })
})

describe("concernsBrainstorm", () => {
  it.each([
    [{ type: "sessions_changed", sessionPaths: ["/root/repo/brainstorm/run/idea.jsonl"] }, true],
    [{ type: "sessions_changed", sessionPaths: ["/home/x/.pi/sessions/a.jsonl"] }, false],
    [{ type: "sessions_changed", sessionPaths: [] }, true],
    [{ type: "other" }, false],
  ])("%j -> %s", (event, expected) => {
    expect(concernsBrainstorm(event, "repo/brainstorm")).toBe(expected)
  })
})
