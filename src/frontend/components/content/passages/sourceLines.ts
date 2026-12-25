// The source lines of a passage selected in rendered Markdown, for the agent and for showing it in Neovim.
// - The blocks the passage touches are certain (sourceBlocks.ts); inside them it is found by its letters and digits, as
//   rendering drops the syntax between them. Not found (a formula, an entity): the lines of the whole blocks

import { blocksShownBy } from "@/components/content/markdown/sourceBlocks"
import { linesOf, type LineRange } from "./passage"

export interface SourcePlace extends LineRange { from: number; to: number }

/** A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column. */
export function rowAndColumn(text: string, offset: number): [number, number] {
  const lineStart = text.lastIndexOf("\n", offset - 1) + 1
  return [text.slice(0, lineStart).split("\n").length - 1, new TextEncoder().encode(text.slice(lineStart, offset)).length]
}

const WORD_CHARACTER = /[\p{L}\p{N}]/u

/** The letters and digits of `text` and where each stands. */
function wordCharacters(text: string): { characters: string; places: number[] } {
  const places: number[] = []
  let characters = ""
  for (let index = 0; index < text.length; index++) {
    if (!WORD_CHARACTER.test(text[index])) continue
    characters += text[index]
    places.push(index)
  }
  return { characters, places }
}

function occurrences(text: string, part: string): number[] {
  const places: number[] = []
  for (let at = text.indexOf(part); at >= 0; at = text.indexOf(part, at + 1)) places.push(at)
  return places
}

/** Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it. */
export function sourcePlaceOf(markdownRoot: HTMLElement, source: string, range: Range): SourcePlace | null {
  const elements = [...(markdownRoot.querySelector(":scope > div")?.children ?? [])]
  const blocks = blocksShownBy(elements, source)
  const touched = elements.flatMap((element, index) => range.intersectsNode(element) ? [index] : [])
  const first = touched[0]
  const last = touched.at(-1)
  if (!blocks || first === undefined || last === undefined) return null
  const from = blocks[first].from
  const to = blocks[last].to
  const inBlocks = wordCharacters(source.slice(from, to))
  const quote = wordCharacters(range.toString()).characters
  const before = document.createRange()
  before.setStartBefore(elements[first])
  before.setEnd(range.startContainer, range.startOffset)
  const repeated = quote === "" ? 0 : occurrences(wordCharacters(before.toString() + range.toString()).characters, quote).length - 1
  const at = quote === "" ? undefined : occurrences(inBlocks.characters, quote)[repeated]
  const place = at === undefined ? { from, to } : { from: from + inBlocks.places[at], to: from + inBlocks.places[at + quote.length - 1] + 1 }
  return { ...place, ...linesOf(source, place.from, place.to) }
}
