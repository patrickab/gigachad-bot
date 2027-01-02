// Sizes and offsets of a PDF's pages in the scrolling viewer, and reading the pages they come from.
import type { DocumentProps } from "react-pdf"

export type PdfDocument = Parameters<NonNullable<DocumentProps["onLoadSuccess"]>>[0]
export type PdfPage = Awaited<ReturnType<PdfDocument["getPage"]>>

/** Widest a page draws at zoom 1, in px. */
export const RENDER_WIDTH = 900
/** Px between two pages. */
export const PAGE_GAP = 12
/** Px left and right of a fitted page. */
export const PAGE_SIDE_GAP = 8

/** The 1-based `page` of `pdf`, null when the document was closed meanwhile. */
export async function openPage(pdf: PdfDocument, page: number): Promise<PdfPage | null> {
  try {
    return await pdf.getPage(page)
  } catch (error) {
    if (pdf.loadingTask.destroyed) return null
    throw error
  }
}

/** Height / width of the 1-based `page`, null when it fails to load. */
export async function readPageAspect(pdf: PdfDocument, page: number): Promise<number | null> {
  try {
    const viewport = (await pdf.getPage(page)).getViewport({ scale: 1 })
    return viewport.height / viewport.width
  } catch {
    return null
  }
}

/** Every page's height / width, `fallback` for pages that fail to load. */
export async function readPageAspects(pdf: PdfDocument, fallback: number): Promise<number[]> {
  return Promise.all(Array.from({ length: pdf.numPages }, async (_, index) => (await readPageAspect(pdf, index + 1)) ?? fallback))
}

/** Top offset of every page at `pageWidth`, relative to the first page. */
function pageTops(aspects: number[], pageWidth: number): number[] {
  const tops: number[] = []
  let top = 0
  for (const aspect of aspects) {
    tops.push(top)
    top += Math.round(pageWidth * aspect) + PAGE_GAP
  }
  return tops
}

/** Top offset of 1-based `page` at `pageWidth`, relative to the first page. */
export function pageTop(aspects: number[], pageWidth: number, page: number): number {
  return pageTops(aspects.slice(0, page), pageWidth)[page - 1]
}

/** Height of all pages at `pageWidth`, each with the gap below it. */
export function pagesHeight(aspects: number[], pageWidth: number): number {
  return aspects.reduce((height, aspect) => height + Math.round(pageWidth * aspect) + PAGE_GAP, 0)
}

/** The `scrollTop` that shows the same spot of the same page once pages are `nextWidth` instead of `previousWidth` px wide. */
export function scrollTopAfterWidthChange(scrollTop: number, aspects: number[], previousWidth: number, nextWidth: number): number {
  const previousTops = pageTops(aspects, previousWidth)
  const nextTops = pageTops(aspects, nextWidth)
  let page = 0
  while (page + 1 < previousTops.length && previousTops[page + 1] <= scrollTop) page++
  const fraction = (scrollTop - previousTops[page]) / (previousWidth * aspects[page])
  return nextTops[page] + fraction * nextWidth * aspects[page]
}
