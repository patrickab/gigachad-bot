// Live frames and videos on presentation slides, placed from the PDF's link annotations.
import { useLoaded } from "@/hooks/useLoaded"
import type { PdfDocument } from "@/components/content/pdf/pdfLayout"
import { fileViewerRawUrl } from "@/lib/client"

/** A box on a slide in fractions of the page, from its top left corner. */
export type SlideBox = { left: number; top: number; width: number; height: number }

/** A live frame over part of a slide: its address and its box. */
export type SlideEmbed = SlideBox & { url: string }

/** A deck video's playable address for the address its link names, null when it cannot be resolved. */
export type VideoSource = (url: string) => string | null

/** The fields of a pdf.js annotation that place a link. `unsafeUrl` is its address as written, `url` only when pdf.js trusts its scheme (a relative address never is). */
interface LinkAnnotation {
  subtype?: string
  url?: string
  unsafeUrl?: string
  rect?: number[]
}

function marksEmbed(url: string): boolean {
  return URL.canParse(url) && new URL(url).searchParams.get("embed") === "1"
}

/** A link's rectangle `[left, bottom, right, top]` as a box on the page `view` `[x0, y0, x1, y1]`, both in PDF points, y upwards. */
function slideBoxOf(rect: number[], view: number[]): SlideBox {
  const [x0, y0, x1, y1] = view
  const [left, bottom, right, top] = rect
  return {
    left: (left - x0) / (x1 - x0),
    top: (y1 - top) / (y1 - y0),
    width: (right - left) / (x1 - x0),
    height: (top - bottom) / (y1 - y0),
  }
}

/** A page's embeds: its links whose address carries `embed=1`, each over the link's rectangle. */
export function slideEmbeds(annotations: LinkAnnotation[], view: number[]): SlideEmbed[] {
  return annotations.flatMap(({ subtype, url, rect }) => {
    if (subtype !== "Link" || !url || !rect || !marksEmbed(url)) return []
    return [{ url, ...slideBoxOf(rect, view) }]
  })
}

const VIDEO_EXTENSION = /\.(mp4|m4v|webm|mov|ogv)$/i

/** Whether a link's address names a video file. hyperref's `\movie[externalviewer]` places its still and links its clip this way. */
export function isVideoUrl(url: string): boolean {
  return VIDEO_EXTENSION.test(url)
}

/** A page's video links: each over the link's rectangle, the `\movie` still under it, their address as written (relative to the deck's folder). */
export function slideVideos(annotations: LinkAnnotation[], view: number[]): SlideEmbed[] {
  return annotations.flatMap(({ subtype, url, unsafeUrl, rect }) => {
    const address = unsafeUrl ?? url
    if (subtype !== "Link" || !address || !rect) return []
    const isVideoLink = isVideoUrl(address) && !marksEmbed(address)
    return isVideoLink ? [{ url: address, ...slideBoxOf(rect, view) }] : []
  })
}

/** An address with a scheme (`https:`, `data:`) or a protocol-relative one (`//host`): it plays as it is. */
const ABSOLUTE_URL = /^([a-z][a-z0-9+.-]*:|\/\/)/i

/** The project folder of a deck PDF the raw file view serves: the parent of the `.latex-build` folder holding it, null while `pdfUrl` carries no `path`. */
function projectFolderOf(pdfUrl: string): string | null {
  const pdfPath = new URL(pdfUrl, window.location.href).searchParams.get("path")
  const buildFolder = pdfPath?.split("/").slice(0, -1)
  return buildFolder?.slice(0, -1).join("/") || null
}

/** The deck's video source. A relative address resolves against the deck's project folder, the folder the build runs in, as TeX itself finds it. */
export function videoSrcOf(pdfUrl: string): VideoSource {
  const projectFolder = projectFolderOf(pdfUrl)
  return (url) => {
    if (ABSOLUTE_URL.test(url)) return url
    if (!projectFolder) return null
    // Resolving against a file URL flattens `.` and `..` the way a path does
    const videoPath = new URL(url, `file://${projectFolder}/`).pathname
    return fileViewerRawUrl(decodeURIComponent(videoPath))
  }
}

/** A deck's embeds with the page each one sits on. */
export type DeckEmbed = SlideEmbed & { page: number }

/** One live frame of the deck. A link whose address repeats on consecutive pages, as on a slide's overlays, keeps one frame
 * across them: `pages` are those pages in order, and the frame tells its applet which of them shows as its step. */
export type DeckFrame = { key: string; url: string; pages: DeckEmbed[] }

/** The deck's frames: every embed starts a frame, unless the page before has a frame with the same address, which it joins. */
export function deckFrames(embeds: DeckEmbed[]): DeckFrame[] {
  const frames: DeckFrame[] = []
  for (const embed of [...embeds].sort((a, b) => a.page - b.page)) {
    const run = frames.find((frame) => frame.url === embed.url && frame.pages[frame.pages.length - 1].page === embed.page - 1)
    if (run) run.pages.push(embed)
    else frames.push({ key: `${embed.page} ${embed.url}`, url: embed.url, pages: [embed] })
  }
  return frames
}

/** Which of a frame's pages shows, its step, or -1 while its pages are off screen. */
export function frameStep(frame: DeckFrame, pageNumber: number): number {
  return frame.pages.findIndex((embed) => embed.page === pageNumber)
}

/** Every live overlay of the deck in page order, none without `pdf` or while they load. */
export function useDeckEmbeds(pdf: PdfDocument | undefined): DeckEmbed[] {
  return useLoaded(pdf ?? null, loadDeckEmbeds).value ?? NO_EMBEDS
}

const NO_EMBEDS: DeckEmbed[] = []

async function loadDeckEmbeds(pdf: PdfDocument): Promise<DeckEmbed[]> {
  const pageOverlays = async (pageNumber: number): Promise<DeckEmbed[]> => {
    const page = await pdf.getPage(pageNumber)
    const annotations = await page.getAnnotations()
    const view = page.view
    return [...slideEmbeds(annotations, view), ...slideVideos(annotations, view)].map((overlay) => ({ ...overlay, page: pageNumber }))
  }
  const pages = await Promise.all(Array.from({ length: pdf.numPages }, (_, index) => pageOverlays(index + 1).catch(() => [])))
  return pages.flat()
}

/** The key an embedded applet hands back to the deck with `postMessage({ type: "deck-key", key })`, null for any other message. */
export function deckKey(message: unknown): string | null {
  if (typeof message !== "object" || message === null) return null
  const { type, key } = message as { type?: unknown; key?: unknown }
  return type === "deck-key" && typeof key === "string" ? key : null
}
