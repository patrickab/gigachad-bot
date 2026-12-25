import { afterEach, expect, it } from "vitest"
import type { PassageComment } from "@/components/content/passages/passage"
import { PDF_SCOPES, pdfSpotsOf, readPdfPassage } from "../pdfPassages"

const DOCUMENT = { key: "/a.pdf", name: "/a.pdf", isReadable: false }
const rect = (left: number, top: number, width: number, height: number) => ({ left, top, width, height, right: left + width, bottom: top + height }) as DOMRect

/** Two pages, the second without its text yet. */
function pages(): HTMLElement {
  const root = document.createElement("div")
  root.innerHTML = [1, 2].map((page) => `<div class="pdf-page" data-page-number="${page}" data-page-points="600">
    <div class="react-pdf__Page__textContent">${page === 1 ? "<span>jumping frogs</span><span>live here</span>" : ""}</div></div>`).join("")
  document.body.append(root)
  return root
}

function select(from: Node, to: Node): Range {
  const range = document.createRange()
  range.setStart(from, 0)
  range.setEnd(to, to.textContent?.length ?? 0)
  getSelection()?.removeAllRanges()
  getSelection()?.addRange(range)
  return range
}

afterEach(() => { document.body.innerHTML = "" })

it("reads a passage with its page, none that reaches over two", () => {
  const root = pages()
  const [first, second] = [...root.querySelectorAll("span")].map((span) => span.firstChild!)
  expect(readPdfPassage(select(first, second), DOCUMENT)).toMatchObject({ page: 1, text: "jumping frogslive here" })
  const range = document.createRange()
  range.setStart(first, 0)
  range.setEnd(root.querySelector('[data-page-number="2"]')!, 0)
  expect(readPdfPassage(range, DOCUMENT)).toBeNull()
})

it("finds no page whose text is not drawn, so its comments do not count as changed", () => {
  const root = pages()
  const on = (page: number) => PDF_SCOPES.find(root, { page, anchor: { quote: "jumping", before: "", after: " frogs" } } as PassageComment)
  expect(on(1)).not.toBeNull()
  expect(on(2)).toBeNull()
  expect(on(3)).toBeNull()
})

it("names the first and last word in PDF points", () => {
  const root = pages()
  const [first, second] = [...root.querySelectorAll("span")].map((span) => span.firstChild!)
  const page = root.querySelector<HTMLElement>('[data-page-number="1"]')!
  page.getBoundingClientRect = () => rect(100, 50, 1200, 1600)
  const range = select(first, second)
  range.getClientRects = () => [rect(200, 90, 100, 20), rect(200, 150, 60, 20)] as unknown as DOMRectList
  expect(pdfSpotsOf(range)).toEqual([
    { page: 1, x: 75, y: 25, word: "jumping" },
    { page: 1, x: 65, y: 55, word: "here" },
  ])
})

it("finds a passage on the page a rebuilt PDF moved it to", () => {
  const root = pages()
  const [first, second] = root.querySelectorAll(".react-pdf__Page__textContent")
  second!.innerHTML = first!.innerHTML
  first!.innerHTML = "<span>a new first page</span>"
  const find = (quote: string) => PDF_SCOPES.find(root, { page: 1, anchor: { quote, before: "", after: "" } } as PassageComment) as HTMLElement
  expect(find("jumping frogs").dataset.pageNumber).toBe("2")
  // Nowhere: its own page shows that it is gone
  expect(find("flying frogs").dataset.pageNumber).toBe("1")
})
