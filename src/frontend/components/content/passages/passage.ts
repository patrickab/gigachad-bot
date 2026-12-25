// A commented passage: how it is remembered, found again in a changed text, and told to an agent. Pure functions, no DOM.
// - A passage is kept as its exact quote with a little text around it and its place, so finding it needs no model:
//   an unchanged text keeps the place, a changed one is searched, and the surroundings decide between several hits
// - `commentsMessage` is the one text every surface sends: each document named once, then its comments in reading order

/** What a comment is about, e.g. one file, one answer, one plan. */
export interface PassageDocument {
  /** Tells documents apart, e.g. the path or a message's id. */
  key: string
  /** How the agent knows it: a path, or words such as "your reply". */
  name: string
  /** The agent can read it at `name`: long quotes are then shortened, as the lines tell the rest. */
  isReadable: boolean
}

/** Where a quote lies in a text, with what is needed to find it once that text changed. */
export interface PassageAnchor {
  quote: string
  before: string
  after: string
  /** Offset of the quote in the text whose fingerprint is `hash`. */
  at: number
  hash: string
}

/** 1-based and inclusive. */
export interface LineRange { start: number; end: number }

export interface PassageComment {
  id: string
  document: PassageDocument
  anchor: PassageAnchor
  /** The passage as the agent reads it (Markdown, formulas as LaTeX); `anchor.quote` is the text as shown. */
  text: string
  /** Where the source holds it, null for a document without lines. */
  lines: LineRange | null
  /** The page of a PDF. */
  page?: number
  /** `lines` as they read in the source of a document made from it, e.g. a built PDF: they are found again by it. */
  source?: PassageAnchor
  /** The passage is no longer in the document, or at no single place: kept up to date by the surface that shows it. */
  isChanged?: boolean
  note: string
}

const CONTEXT_CHARS = 48
/** A readable document's quote longer than this is told by its first and last words. */
const LONG_QUOTE_CHARS = 160
const QUOTE_END_CHARS = 60

/** A short fingerprint (FNV-1a) with the length: tells whether a text changed, nothing more. */
export function textHash(text: string): string {
  let hash = 0x811c9dc5
  for (let index = 0; index < text.length; index++) hash = Math.imul(hash ^ text.charCodeAt(index), 0x01000193)
  return `${text.length.toString(36)}-${(hash >>> 0).toString(36)}`
}

export function anchorAt(text: string, from: number, to: number): PassageAnchor {
  return {
    quote: text.slice(from, to),
    before: text.slice(Math.max(0, from - CONTEXT_CHARS), from),
    after: text.slice(to, to + CONTEXT_CHARS),
    at: from,
    hash: textHash(text),
  }
}

function sharedEnd(first: string, second: string): number {
  let length = 0
  while (length < first.length && length < second.length && first.at(-1 - length) === second.at(-1 - length)) length++
  return length
}

function sharedStart(first: string, second: string): number {
  let length = 0
  while (length < first.length && length < second.length && first[length] === second[length]) length++
  return length
}

/** Where `text` holds the passage now, null when it is gone or no single place fits best. `currentHash`: the text's, for a caller that looks for many. */
export function locate(text: string, { quote, before, after, at, hash }: PassageAnchor, currentHash = textHash(text)): number | null {
  if (quote === "") return null
  if (currentHash === hash) return at
  let best: number | null = null
  let bestScore = -1
  let isTied = false
  for (let place = text.indexOf(quote); place >= 0; place = text.indexOf(quote, place + 1)) {
    const end = place + quote.length
    const score = sharedEnd(before, text.slice(Math.max(0, place - before.length), place)) + sharedStart(after, text.slice(end, end + after.length))
    if (score === bestScore) isTied = true
    if (score <= bestScore) continue
    best = place
    bestScore = score
    isTied = false
  }
  return isTied ? null : best
}

/** The whole lines `start` to `end` of `text`, null when it has none such or they are blank: nothing would find them again. */
export function anchorOfLines(text: string, { start, end }: LineRange): PassageAnchor | null {
  const lines = text.split("\n")
  if (start < 1 || end < start || end > lines.length) return null
  const quote = lines.slice(start - 1, end).join("\n")
  if (quote.trim() === "") return null
  const from = lines.slice(0, start - 1).reduce((length, line) => length + line.length + 1, 0)
  return anchorAt(text, from, from + quote.length)
}

const wordsOf = (text: string) => text.normalize("NFKC").toLowerCase().match(/\p{L}{3,}/gu) ?? []

/** Fewer words than this are found in many places: they prove nothing. */
const MIN_TELLING_WORDS = 3

/** Whether `source` can be what `shown` was made from: it holds the first, the last and most of the shown words. False with too few words to tell by. */
export function holdsWordsOf(source: string, shown: string): boolean {
  const words = wordsOf(shown)
  const sourceWords = new Set(wordsOf(source))
  const held = words.filter((word) => sourceWords.has(word)).length
  return words.length >= MIN_TELLING_WORDS && sourceWords.has(words[0]!) && sourceWords.has(words.at(-1)!) && held * 2 > words.length
}

export function linesOf(text: string, from: number, to: number): LineRange {
  const start = text.slice(0, from).split("\n").length
  const covered = text.slice(from, to).replace(/\n+$/, "")
  return { start, end: start + covered.split("\n").length - 1 }
}

function shortened(quote: string): string {
  const flat = quote.replace(/\s+/g, " ").trim()
  if (flat.length <= LONG_QUOTE_CHARS) return flat
  return `${flat.slice(0, QUOTE_END_CHARS).replace(/\s+\S*$/, "")} … ${flat.slice(-QUOTE_END_CHARS).replace(/^\S*\s+/, "")}`
}

function placeName({ lines, page }: PassageComment): string {
  const parts = [
    // Lines name the place alone: the page they are built to moves with every edit
    page === undefined || lines ? null : `page ${page}`,
    lines && (lines.start === lines.end ? `line ${lines.start}` : `lines ${lines.start}-${lines.end}`),
  ]
  return parts.filter(Boolean).join(", ")
}

const indented = (text: string, prefix: string) => text.split("\n").map((line) => `   ${prefix}${line}`.trimEnd()).join("\n")

// The blank line keeps the note out of the quote: Markdown would take the next line as part of it
function commentEntry(comment: PassageComment, number: number): string {
  const { isChanged = false } = comment
  const place = isChanged ? "the text has changed since, it read" : placeName(comment)
  // A changed passage is nowhere to be read any more, so it is quoted in full
  const quote = comment.document.isReadable && comment.lines && !isChanged ? shortened(comment.text) : comment.text.trim()
  return `${number}. ${place ? `${place}:` : "On:"}\n${indented(quote, "> ")}\n\n${indented(comment.note.trim(), "")}`
}

const byPlace = (first: PassageComment, second: PassageComment) =>
  (first.page ?? 0) - (second.page ?? 0) || (first.lines?.start ?? 0) - (second.lines?.start ?? 0) || first.anchor.at - second.anchor.at

/**
 * `comments` as one message to an agent.
 *
 * It never starts with a note: one starting with `/` or `!` would run as a command.
 */
export function commentsMessage(comments: readonly PassageComment[]): string {
  const documents = Map.groupBy(comments, ({ document }) => document.key)
  let number = 0
  return [...documents.values()].map((group) => {
    const entries = group.toSorted(byPlace).map((comment) => commentEntry(comment, ++number))
    return [`Comments on ${group[0].document.name}:`, ...entries].join("\n\n")
  }).join("\n\n")
}
