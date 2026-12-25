import { expect, it } from "vitest"
import { offsetsOf, rangeAt, shownText, wholeWords } from "../shownText"
import { rowAndColumn, sourcePlaceOf } from "../sourceLines"

function rendered(html: string): HTMLElement {
  const root = document.createElement("div")
  root.innerHTML = `<div>${html}</div>`
  document.body.append(root)
  return root
}

function rangeOver(root: HTMLElement, quote: string, nth = 0): Range {
  const shown = shownText(root)
  let at = shown.text.indexOf(quote)
  for (let skipped = 0; skipped < nth; skipped++) at = shown.text.indexOf(quote, at + 1)
  const range = rangeAt(shown, at, at + quote.length)
  if (!range) throw new Error(`"${quote}" is not shown`)
  return range
}

it("maps offsets to a range over several elements and back", () => {
  const root = rendered("<p>one <strong>two</strong> three</p><p>four</p>")
  const range = rangeOver(root, "two threefour")
  expect(range.toString()).toBe("two threefour")
  const shown = shownText(root)
  expect(offsetsOf(shown, range)).toEqual({ from: shown.text.indexOf("two"), to: shown.text.length })
})

it("leaves out interface and a formula's hidden copy", () => {
  expect(shownText(rendered('<p>a<button>Copy</button><span class="katex-mathml">hidden</span>b</p>')).text).toBe("ab")
})

const SOURCE = "# Title\n\nSome **bold** text\nover two lines.\n\n- same item\n- same item\n\n$$\nx\n$$\n"
const HTML = "<h1>Title</h1><p>Some <strong>bold</strong> text\nover two lines.</p><ul><li>same item</li><li>same item</li></ul><p>𝑥</p>"

it("finds the source of a passage through its syntax", () => {
  const root = rendered(HTML)
  const place = sourcePlaceOf(root, SOURCE, rangeOver(root, "bold text\nover"))
  expect(place).toMatchObject({ start: 3, end: 4 })
  expect(SOURCE.slice(place?.from, place?.to)).toBe("bold** text\nover")
})

it("tells a repeated passage by what comes before it", () => {
  const root = rendered(HTML)
  expect(sourcePlaceOf(root, SOURCE, rangeOver(root, "same item", 1))).toMatchObject({ start: 7, end: 7 })
})

it("answers the whole block where the text is not in the source, null where the blocks do not match", () => {
  const root = rendered(HTML)
  expect(sourcePlaceOf(root, SOURCE, rangeOver(root, "𝑥"))).toMatchObject({ start: 9, end: 11 })
  expect(sourcePlaceOf(root, "only one block", rangeOver(root, "Title"))).toBeNull()
})

it("counts rows from 0 and columns in bytes, as Neovim does", () => {
  expect(rowAndColumn("ab\näö x", "ab\näö ".length)).toEqual([1, 5])
  expect(rowAndColumn("ab", 0)).toEqual([0, 0])
})

it("takes the words a selection begins and ends in whole, and no neighbour at a word's edge", () => {
  const root = rendered("<p>They jump very far from here</p><p>Next</p>")
  expect(wholeWords(rangeOver(root, "ump very fa")).toString()).toBe("jump very far")
  expect(wholeWords(rangeOver(root, "jump very")).toString()).toBe("jump very")
  expect(wholeWords(rangeOver(root, " very ")).toString()).toBe(" very ")
  expect(wholeWords(rangeOver(root, "her")).toString()).toBe("here")
})
