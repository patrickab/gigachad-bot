// What an address of the app opens: its open parameter decoded, malformed ones ignored, and removed once opened.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { parseOpenParam, withoutOpenParam } from "../deepLink"

function encode(payload: unknown): string {
  const bytes = new TextEncoder().encode(JSON.stringify(payload))
  return btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "")
}

describe("parseOpenParam", () => {
  it("opens a chat by its history file", () => {
    expect(parseOpenParam(`?open=${encode({ kind: "chat", history_file: "proj/chat.json" })}`)).toEqual({ kind: "chat", historyFile: "proj/chat.json" })
  })

  it("decodes non-ASCII paths and urlsafe characters", () => {
    const path = "projekt/übersicht ~ ?>.md"
    expect(parseOpenParam(`?x=1&open=${encode({ kind: "document", path, project_slug: null })}`)).toEqual({ kind: "item", item: { kind: "document", path, projectSlug: null } })
  })

  it("accepts plain base64 whose plus signs arrived unescaped", () => {
    const path = "a>>>b???c.md"
    const plain = btoa(JSON.stringify({ kind: "document", path }))
    expect(plain).toContain("+")
    expect(parseOpenParam(`?open=${plain}`)).toEqual({ kind: "item", item: { kind: "document", path, projectSlug: null } })
  })

  it.each([
    ["a workbench file", { kind: "workbench", path: "notes/a.md", project_slug: "demo" }, { kind: "workbench", path: "notes/a.md", projectSlug: "demo" }],
    ["a repository's changes", { kind: "diff", path: "/home/u/repo" }, { kind: "diff", path: "/home/u/repo", projectSlug: null }],
    ["a repository's factory board", { kind: "factory", path: "/home/u/repo" }, { kind: "factory", path: "/home/u/repo", projectSlug: null }],
    [
      "an agent thread",
      { kind: "thread", thread_id: "t-1", cwd: "/home/u/repo", project_slug: "demo" },
      { kind: "pi", path: "repo", projectSlug: "demo", pi: { threadId: "t-1", repo: "/home/u/repo" } },
    ],
  ])("opens %s", (_name, payload, item) => {
    expect(parseOpenParam(`?open=${encode(payload)}`)).toEqual({ kind: "item", item })
  })

  it.each([
    ["not base64", "?open=%%%"],
    ["not json", `?open=${btoa("nope")}`],
    ["unknown kind", `?open=${encode({ kind: "terminal", path: "/x" })}`],
    ["a workbench file without a path", `?open=${encode({ kind: "workbench" })}`],
    ["an empty repository path", `?open=${encode({ kind: "diff", path: "" })}`],
    ["a repository path that is no string", `?open=${encode({ kind: "factory", path: 1 })}`],
    ["a thread without its folder", `?open=${encode({ kind: "thread", thread_id: "t-1" })}`],
    ["a thread with an empty id", `?open=${encode({ kind: "thread", thread_id: "", cwd: "/x" })}`],
  ])("ignores %s", (_name, search) => {
    expect(parseOpenParam(search)).toBeNull()
  })
})

describe("withoutOpenParam", () => {
  it.each([
    ["the only parameter", "/?open=abc", "/"],
    ["a parameter between others", "/app?x=1&open=abc&reopen=2#part", "/app?x=1&reopen=2#part"],
    ["no open parameter", "/app?x=1#open=abc", "/app?x=1#open=abc"],
  ])("removes only the open parameter: %s", (_name, address, expected) => {
    expect(withoutOpenParam(new URL(address, "https://gigachad.test"))).toBe(expected)
  })
})
