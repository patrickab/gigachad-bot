// `[[name]]` and `[[name|text]]` links between notes: as Markdown links the renderer draws, and which notes they connect.
import type { ZettelkastenEntry } from "@/lib/client"

const LINK_PREFIX = "#zettelkasten/"
/** Code, which keeps its brackets, or a note link. An unclosed fence runs to the end. genai-host finds a note's `links` by the same rule (`store.ts`). */
const CODE_OR_LINK = /(^|\n)(`{3,}|~{3,})[\s\S]*?(?:\n\2|$(?![\s\S]))|(`+)(?!`)[\s\S]*?[^`]\3(?!`)|\[\[([^\]|\n]+)(?:\|([^\]\n]+))?\]\]/g

const escaped = (text: string) => text.replace(/[\\[\]]/g, "\\$&")

/** Parentheses too, which would end the link's target. */
const encodedName = (name: string) => encodeURIComponent(name).replace(/[()]/g, (bracket) => `%${bracket.charCodeAt(0).toString(16)}`)

/** `body` with its note links as Markdown links, named by `titleOf` where they bring no text. */
export function withNoteLinks(body: string, titleOf: (name: string) => string | undefined): string {
  return body.replace(CODE_OR_LINK, (match, _start, _fence, _ticks, name?: string, text?: string) => {
    if (name === undefined) return match
    const target = name.trim()
    return `[${escaped(text?.trim() || titleOf(target) || target)}](${LINK_PREFIX}${encodedName(target)})`
  })
}

const IMAGE = /(?<=^!\[[^\]\n]*\]\()imgs\/([a-z0-9-]+\.png)(?=\)$)/
const CODE_OR_IMAGE = /(^|\n)(`{3,}|~{3,})[\s\S]*?(?:\n\2|$(?![\s\S]))|(`+)(?!`)[\s\S]*?[^`]\3(?!`)|!\[[^\]\n]*\]\(imgs\/[a-z0-9-]+\.png\)/g

/** `body` with the images of the zettelkasten's own `imgs` folder read through the backend, wherever its note lies. */
export function withNoteImages(body: string): string {
  return body.replace(CODE_OR_IMAGE, (match) => match.replace(IMAGE, (_path, name: string) => `/api/pi/zettelkasten/image?name=${name}`))
}

/** The note a link's `href` names, null for any other link. */
export function linkedNote(href: string | null | undefined): string | null {
  return href?.startsWith(LINK_PREFIX) ? decodeURIComponent(href.slice(LINK_PREFIX.length)) : null
}

/** The notes among `notes` that link to `name`. */
export const linkingTo = (name: string, notes: readonly ZettelkastenEntry[]) => notes.filter((note) => note.name !== name && note.links.includes(name))

/** Every two of `notes` with a link between them, once, whichever way it points. */
export function linkPairs(notes: readonly ZettelkastenEntry[]): [string, string][] {
  const names = new Set(notes.map(({ name }) => name))
  const pairs = notes.flatMap(({ name, links }) => links.filter((target) => target !== name && names.has(target)).map((target) => [name, target].sort() as [string, string]))
  return [...new Map(pairs.map((pair) => [pair.join("|"), pair])).values()]
}
