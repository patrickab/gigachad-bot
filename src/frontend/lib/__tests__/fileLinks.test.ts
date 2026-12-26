// Links in agent answers: which open a local file, and that no malformed percent escape throws while rendering.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { resolveLocalFileHref } from "@/lib/fileLinks"

describe("resolveLocalFileHref", () => {
  it.each([
    ["a web URL with a non-UTF-8 escape", "https://example.org/caf%E9", null],
    ["a web URL half streamed between two escapes", "https://de.wikipedia.org/wiki/M%C3", null],
    ["a web URL half streamed inside an escape", "https://de.wikipedia.org/wiki/M%C3%", null],
    ["a web URL with valid escapes", "https://de.wikipedia.org/wiki/M%C3%BCnchen", null],
    ["an absolute path with a bad escape", "/tmp/caf%E9.md", "/tmp/caf%E9.md"],
    ["a relative path with a bad escape", "docs/100%.md:12", "/repo/docs/100%.md"],
    ["a file:// link with a bad escape", "file:///tmp/caf%E9.md", "/tmp/caf%E9.md"],
    ["an encoded absolute path", "/tmp/M%C3%BCnchen%20plan.md", "/tmp/München plan.md"],
    ["an encoded relative path", "../notes/a%20b.md", "/notes/a b.md"],
    ["an encoded line suffix", "src/a.ts%3A3", "/repo/src/a.ts"],
    ["an encoded file:// link", "file:///tmp/a%20b.md#top", "/tmp/a b.md"],
  ])("resolves %s", (_case, href, path) => {
    expect(resolveLocalFileHref(href, "/repo")).toBe(path)
  })
})

it("spells a home path out where the base tells the home directory", () => {
  expect(resolveLocalFileHref("~/talk/main.tex", "/home/ada/repo")).toBe("/home/ada/talk/main.tex")
  expect(resolveLocalFileHref("~/talk/main.tex", "/srv/repo")).toBe("~/talk/main.tex")
})
