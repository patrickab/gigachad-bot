// Which tags in a model's text stay visible as text instead of becoming HTML.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { escapeLiteralTags } from "@/components/content/markdown/literalTags"

const ALLOWED = new Set(["b", "i", "br", "details", "summary", "table", "tr", "td"])
const escape = (...htmlValues: string[]) => escapeLiteralTags(htmlValues, ALLOWED)

describe("escapeLiteralTags", () => {
  it.each([
    ["unknown tags", ["<skill>", "</skill>", "<num>"], ["&lt;skill>", "&lt;/skill>", "&lt;num>"]],
    ["a lone allowed tag", ["<b>"], ["&lt;b>"]],
    ["a stray closing tag", ["</i>"], ["&lt;/i>"]],
    ["a pair split over nodes", ["<b>", "</b>"], ["<b>", "</b>"]],
    ["void and attributed tags", ['<br>', '<b class="x">y</b>'], ["<br>", '<b class="x">y</b>']],
    ["an unclosed tag inside a pair", ["<b><i>x</b>"], ["<b>&lt;i>x</b>"]],
    ["unknown tags inside allowed HTML", ["<table><tr><td><num></td></tr></table>"], ["<table><tr><td>&lt;num></td></tr></table>"]],
    ["a block with markdown between", ["<details>\n<summary>t</summary>", "</details>"], ["<details>\n<summary>t</summary>", "</details>"]],
  ])("%s", (_, input, expected) => {
    expect(escape(...input)).toEqual(expected)
  })
})
