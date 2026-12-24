// @vitest-environment node
// Tests of the tab items of a repository's board and its tasks: the path written and read back.
import { describe, it, expect } from "vitest"
import { factoryItem, parseFactoryPath } from "@/features/factory/items"

describe("factory items", () => {
  it("names a repo's board by its path", () => {
    const item = factoryItem("/home/me/git/gigachad")
    expect(item).toEqual({ kind: "factory", path: "/home/me/git/gigachad", projectSlug: null })
    expect(parseFactoryPath(item.path)).toEqual({ repo: "/home/me/git/gigachad", taskId: null })
  })

  it.each([
    ["whatever the path ends in", "/home/me/git/a@b/abcdef12", "0123456789abcdef0123456789abcdef"],
    ["with an id the core gives (a dashed UUID)", "/home/me/git/gigachad", "b988f8c9-ac15-4531-9d57-bcb757a15526"],
  ])("names a task by its id and its repo's path, %s", (_case, repo, taskId) => {
    expect(parseFactoryPath(factoryItem(repo, taskId).path)).toEqual({ repo, taskId })
  })
})
