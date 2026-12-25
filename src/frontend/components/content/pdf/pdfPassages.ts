// Passages of a PDF for `Passages`: kept per page, as only the pages near the shown one have their text in the DOM.
import type { PassageScopes, ReadPassage } from "@/components/content/passages/Passages"
import type { PassageAnchor, PassageDocument } from "@/components/content/passages/passage"
import { shownText } from "@/components/content/passages/shownText"

const PAGE = ".pdf-page[data-page-number]"
/** The text layer react-pdf draws over a page. */
const TEXT_LAYER = ".react-pdf__Page__textContent"

const elementOf = (node: Node) => node instanceof Element ? node : node.parentElement
const pageOf = (node: Node) => elementOf(node)?.closest<HTMLElement>(PAGE) ?? null

/** Enough of a quote's surroundings to know it on another page. */
const NEIGHBOUR_CHARS = 12

/** Whether `page` holds the passage: a rebuilt PDF may have moved it there. */
function holds(page: HTMLElement, { quote, before, after }: PassageAnchor): boolean {
  const text = shownText(page).text
  return quote !== "" && (text.includes(before.slice(-NEIGHBOUR_CHARS) + quote) || text.includes(quote + after.slice(0, NEIGHBOUR_CHARS)))
}

export const PDF_SCOPES: PassageScopes = {
  of: pageOf,
  find: (root, { page, anchor }) => {
    const element = root.querySelector<HTMLElement>(`.pdf-page[data-page-number="${page}"]`)
    // A page without its text yet cannot tell whether a passage is gone
    if (!element?.querySelector(TEXT_LAYER)?.textContent) return null
    if (holds(element, anchor)) return element
    return [...root.querySelectorAll<HTMLElement>(PAGE)].find((candidate) => candidate !== element && holds(candidate, anchor)) ?? element
  },
}

/** The selected text when it lies on one page. */
export function readPdfPassage(range: Range, document: PassageDocument): ReadPassage | null {
  const page = pageOf(range.startContainer)
  const text = window.getSelection()?.toString().trim()
  if (!page || !text || !page.contains(range.endContainer)) return null
  return { text, page: Number(page.dataset.pageNumber), document }
}

/** A spot on a page in PDF points from its top-left corner, with the word there. */
export interface PdfSpot { page: number; x: number; y: number; word: string }

const middleOf = (page: HTMLElement, rect: DOMRect, word: string): PdfSpot | null => {
  const box = page.getBoundingClientRect()
  const points = Number(page.dataset.pagePoints)
  if (!points || box.width <= 0) return null
  const scale = points / box.width
  return { page: Number(page.dataset.pageNumber), x: (rect.left + rect.width / 2 - box.left) * scale, y: (rect.top + rect.height / 2 - box.top) * scale, word }
}

/** The first and the last word of `range`, where SyncTeX looks up the source. */
export function pdfSpotsOf(range: Range): PdfSpot[] {
  const page = pageOf(range.startContainer)
  const rects = [...range.getClientRects()].filter((rect) => rect.width > 0 && rect.height > 0)
  const words = range.toString().match(/[\p{L}\p{N}]+/gu) ?? []
  const first = rects[0]
  const last = rects.at(-1)
  if (!page || !first || !last) return []
  return [middleOf(page, first, words[0] ?? ""), middleOf(page, last, words.at(-1) ?? "")].filter((spot) => spot !== null)
}
