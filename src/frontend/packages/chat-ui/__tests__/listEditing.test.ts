// What Enter and Tab do to a markdown list while typing.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { itemEnd, listEnter, listTab, type TextEdit } from "../src/listEditing.ts"

/** Applies the edit to the text around `|`, the caret. */
function after(marked: string, edit: (text: string, cursor: number) => TextEdit | null): string | null {
  const cursor = marked.indexOf("|")
  const text = marked.replace("|", "")
  const result = edit(text, cursor)
  if (!result) return null
  const next = text.slice(0, result.from) + result.insert + text.slice(result.to)
  return `${next.slice(0, result.caret)}|${next.slice(result.caret)}`
}

describe("listEnter", () => {
  it.each([
    ["- one|", "- one\n- |"],
    ["- a\n  - b|", "- a\n  - b\n  - |"],
    ["- a\n  - b\n  - |", "- a\n  - b\n- |"],
    ["- a\n- |", "- a\n|"],
    ["1. a\n   - b\n   - |", "1. a\n   - b\n2. |"],
    ["- [x] done|", "- [x] done\n- [ ] |"],
    ["- one|two", null],
    ["plain|", null],
  ])("%j gives %j", (before, expected) => expect(after(before, listEnter)).toBe(expected))
})

describe("listTab", () => {
  it.each([
    ["- a\n- b|", false, "- a\n  - b|"],
    ["1. a\n2. b|", false, "1. a\n   1. b|"],
    ["- a|", false, "- a|"],
    ["- a\n  - b|", true, "- a\n- b|"],
    ["plain|", false, null],
  ])("%j, outdent %s, gives %j", (before, outdent, expected) => {
    expect(after(before, (text, cursor) => listTab(text, cursor, outdent))).toBe(expected)
  })
})

describe("itemEnd", () => {
  it("finds the line of an item, code in between is no item", () => {
    const text = "- a\n  ```\n  - code\n  ```\n  - b\n- c"
    expect([0, 1, 2, 9].map((index) => text.slice(0, itemEnd(text, index)).split("\n").at(-1))).toEqual(["- a", "  - b", "- c", "- c"])
  })
})
