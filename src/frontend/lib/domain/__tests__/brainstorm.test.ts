// Tests of lib/domain/brainstorm.ts: the plan store name.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { planStore } from "@/lib/domain/brainstorm"

describe("planStore", () => {
  it("names the plan store by the repository's directory", () => {
    expect(planStore({ repo: "/home/u/git/repo", store: "repo/brainstorm" }, "backlog")).toBe("repo/backlog")
  })
})
