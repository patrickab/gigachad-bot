// @vitest-environment node
import { describe, expect, it } from "vitest"
import { isInside, kindOf, relativeIn } from "../paths"

describe("kindOf", () => {
  it.each([
    ["/repo/Scan.PDF", "pdf"],
    ["/repo/photo.JPG", "image"],
    ["/repo/README.md", "markdown"],
    ["note/board.canvas", "canvas"],
    ["/repo/board.canvas", "canvas"],
    ["/repo/loss.plot.json", "plot"],
    ["/repo/loss.json", "text"],
    ["/repo/train.ipynb", "notebook"],
    ["project/shop/document/train.ipynb", "text"],
    ["graph/shop/backend/api.c4", "architecture"],
    ["/repo/graph/shop/api.c4", "text"],
    ["/repo/.env", "text"],
  ])("takes %s for %s", (path, kind) => {
    expect(kindOf(path)).toBe(kind)
  })
})

describe("isInside", () => {
  it("matches the directory and below it, never a sibling sharing its prefix", () => {
    expect(isInside("/a/foo", "/a/foo")).toBe(true)
    expect(isInside("/a/foo/src", "/a/foo/")).toBe(true)
    expect(isInside("/a/foobar", "/a/foo")).toBe(false)
    expect(isInside("/a", "/a/foo")).toBe(false)
  })
})

describe("relativeIn", () => {
  it("shortens a path below the directory and leaves any other unchanged", () => {
    expect(relativeIn("/home/me/thesis", "/home/me/thesis/chapters/intro.tex")).toBe("chapters/intro.tex")
    expect(relativeIn("/home/me/thesis/", "/home/me/thesis/main.tex")).toBe("main.tex")
    expect(relativeIn("/home/me/thesis", "/home/me/thesis-old/main.tex")).toBe("/home/me/thesis-old/main.tex")
  })
})
