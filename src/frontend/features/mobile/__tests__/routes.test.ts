// The addresses of the phone UI's pages and the ids read back from them.
// @vitest-environment node
import { describe, expect, it } from "vitest"

import { canvasHref, chatHref, documentHref, fileHref, threadHref } from "@/features/mobile/routes"

const AWKWARD_VALUES = [
  "plain-id",
  "/home/user/notes/a b.md",
  "what?.md",
  "a&b=c",
  "chapter#2",
  "100% done+more",
  "Übersicht/日本語 🚀.pdf",
]

/** The route path and query params as a page sees them through `useSearchParams`. */
function readHref(href: string): { path: string; params: URLSearchParams } {
  const url = new URL(href, "https://app.example")
  return { path: url.pathname, params: url.searchParams }
}

describe("mobile href builders", () => {
  const singleParamRoutes = [
    { build: threadHref, path: "/m/thread", param: "id" },
    { build: chatHref, path: "/m/chat", param: "file" },
    { build: canvasHref, path: "/m/canvas", param: "key" },
    { build: documentHref, path: "/m/document", param: "path" },
  ]

  it.each(singleParamRoutes.flatMap((route) => AWKWARD_VALUES.map((value) => ({ ...route, value }))))(
    "$path round-trips $param=$value",
    ({ build, path, param, value }) => {
      const read = readHref(build(value))
      expect(read.path).toBe(path)
      expect(read.params.get(param)).toBe(value)
    },
  )

  it.each(AWKWARD_VALUES)("/m/file round-trips kind and path=%s", (value) => {
    const read = readHref(fileHref("architecture", value))
    expect(read.path).toBe("/m/file")
    expect(read.params.get("kind")).toBe("architecture")
    expect(read.params.get("path")).toBe(value)
  })
})
