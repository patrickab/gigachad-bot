/**
 * Coloured terminal text of a tool's output, as data: the lines and, per line, its spans.
 *
 * - An output with ANSI colours keeps exactly those; any other output is coloured by meaning (errors, passes, warnings,
 *   paths, numbers, the lines of a `git diff`)
 * - Colours by meaning are found per line on demand (`meaningSpans`), so a long output costs only its shown lines
 */
export type TerminalTone = "red" | "green" | "yellow" | "blue" | "magenta" | "cyan" | "number" | "dim"

export interface TerminalSpan {
  text: string
  tone?: TerminalTone
  /** A 256-colour or true-colour ANSI value, as CSS. */
  color?: string
  bold?: boolean
  dim?: boolean
  italic?: boolean
  underline?: boolean
}

/** A line whose spans the output's ANSI colours set, or plain text still to be coloured by meaning. */
export type TerminalLine = string | TerminalSpan[]

const ESC = "\u001b"
const BEL = "\u0007"
/** OSC (titles, links) and every CSI sequence that is no colour: cursor moves, clears. */
const OTHER_ESCAPES = new RegExp(`${ESC}\\][^${BEL}${ESC}]*(?:${BEL}|${ESC}\\\\)|${ESC}\\[[0-9;?]*[@-ln-~]|${ESC}[()][A-Z0-9]`, "g")
const COLOR_ESCAPE = new RegExp(`${ESC}\\[([0-9;]*)m`, "g")

const ANSI_TONES: (TerminalTone | undefined)[] = ["dim", "red", "green", "yellow", "blue", "magenta", "cyan", undefined]
const CUBE_LEVELS = [0, 95, 135, 175, 215, 255]

/** The lines of `text`; a line rewritten with carriage returns (a progress bar) keeps its last state. */
export function terminalLines(text: string): TerminalLine[] {
  const lines = text.replace(OTHER_ESCAPES, "").replace(/\r+\n/g, "\n").split("\n")
    .map((line) => line.includes("\r") ? line.split("\r").findLast((part) => part !== "") ?? "" : line)
  if (!lines.some((line) => line.includes(ESC))) return lines
  let style: Omit<TerminalSpan, "text"> = {}
  return lines.map((line) => {
    const spans: TerminalSpan[] = []
    let from = 0
    for (const match of line.matchAll(COLOR_ESCAPE)) {
      if (match.index > from) spans.push({ ...style, text: line.slice(from, match.index) })
      style = styleAfter(style, match[1])
      from = match.index + match[0].length
    }
    if (from < line.length) spans.push({ ...style, text: line.slice(from) })
    return spans
  })
}

/** `style` after one `ESC[…m` sequence; background colours are left out. */
function styleAfter(style: Omit<TerminalSpan, "text">, codes: string): Omit<TerminalSpan, "text"> {
  let next = { ...style }
  const values = codes.split(";").map(Number)
  for (let index = 0; index < values.length; index++) {
    const code = values[index]
    if (code === 0) next = {}
    else if (code === 1) next.bold = true
    else if (code === 2) next.dim = true
    else if (code === 3) next.italic = true
    else if (code === 4) next.underline = true
    else if (code === 22) { next.bold = undefined; next.dim = undefined }
    else if (code === 23) next.italic = undefined
    else if (code === 24) next.underline = undefined
    else if (code >= 30 && code <= 37) { next.tone = ANSI_TONES[code - 30]; next.color = undefined }
    else if (code >= 90 && code <= 97) { next.tone = ANSI_TONES[code - 90]; next.color = undefined }
    else if (code === 39) { next.tone = undefined; next.color = undefined }
    else if (code === 38 || code === 48) {
      const isIndexed = values[index + 1] === 5
      const isForeground = code === 38
      if (isForeground && isIndexed) Object.assign(next, indexedColor(values[index + 2]))
      else if (isForeground) { next.tone = undefined; next.color = `rgb(${values.slice(index + 2, index + 5).map((value) => value || 0).join(" ")})` }
      index += isIndexed ? 2 : 4
    }
  }
  return next
}

function indexedColor(value: number): Pick<TerminalSpan, "tone" | "color"> {
  if (!(value >= 0 && value <= 255)) return { tone: undefined, color: undefined }
  if (value < 16) return { tone: ANSI_TONES[value % 8], color: undefined }
  if (value >= 232) return { tone: undefined, color: `rgb(${Array(3).fill(8 + (value - 232) * 10).join(" ")})` }
  const cube = value - 16
  return { tone: undefined, color: `rgb(${[Math.floor(cube / 36), Math.floor(cube / 6) % 6, cube % 6].map((level) => CUBE_LEVELS[level]).join(" ")})` }
}

/** Longer lines (minified code, data) stay plain: their colours say nothing and cost time. */
const MAX_COLORED_LINE_CHARS = 2_000

const SEGMENT = String.raw`[\w@.+\-]+`
const POSITION = String.raw`(?::\d+){0,2}`
/** Named groups are tones; the first alternative that matches at a place wins. */
const MEANINGS = new RegExp([
  String.raw`(?<dim>\b0 (?:errors?|failed|failures?|warnings?)\b)`,
  String.raw`(?<blue>https?:\/\/[^\s"'<>)\]]+`
    + String.raw`|(?<![\w\/.\-])(?:(?:~|\.{1,2})?\/${SEGMENT}(?:\/${SEGMENT})*|${SEGMENT}(?:\/${SEGMENT})*\/[\w@+\-.]*\.[A-Za-z]\w{0,9})${POSITION}`
    + String.raw`|(?<![\w\/.\-])[\w@+\-.]+\.[A-Za-z]\w{0,9}:\d+(?::\d+)?)`,
  String.raw`(?<red>\bCommand (?:exited with code \d+|timed out after [\d.]+ seconds|aborted)|(?:\b\d+ )?\b(?:[Ee]rrors?|ERRORS?|[Ff]ailed|FAILED|FAIL|[Ff]ailures?|[Ff]atal|FATAL|panic|Traceback|[Ee]xception)\b|\b[A-Z]\w*(?:Error|Exception)\b|[✗✘✖])`,
  String.raw`(?<green>(?:\b\d+ )?\b(?:passed|PASSED|PASS|succeeded|successful(?:ly)?|OK)\b|[✓✔])`,
  String.raw`(?<yellow>(?:\b\d+ )?\b(?:[Ww]arn(?:ing)?s?|WARN(?:ING)?S?)\b)`,
  String.raw`(?<number>(?<![\w.#\-])\d+(?:[.,]\d+)*(?:%|ms|s|[kKMG]i?B)?(?![\w\-]))`,
].join("|"), "g")

/** Whether an output is a unified diff, whose added and removed lines are coloured whole. */
export function isDiffOutput(text: string): boolean {
  return /^(?:diff --git |@@ -\d+(?:,\d+)? \+\d+)/m.test(text)
}

/** `line` coloured by what its parts mean. */
export function meaningSpans(line: string, isDiff = false): TerminalSpan[] {
  if (line.length > MAX_COLORED_LINE_CHARS) return [{ text: line }]
  if (isDiff) {
    if (/^(?:diff --git |index |\+\+\+ |--- )/.test(line)) return [{ text: line, tone: "dim" }]
    if (line.startsWith("@@")) return [{ text: line, tone: "cyan" }]
    if (line.startsWith("+")) return [{ text: line, tone: "green" }]
    if (line.startsWith("-")) return [{ text: line, tone: "red" }]
    return [{ text: line }]
  }
  const spans: TerminalSpan[] = []
  let from = 0
  for (const match of line.matchAll(MEANINGS)) {
    const tone = Object.entries(match.groups!).find(([, text]) => text !== undefined)![0] as TerminalTone
    if (match.index > from) spans.push({ text: line.slice(from, match.index) })
    spans.push({ text: match[0], tone })
    from = match.index + match[0].length
  }
  if (from < line.length) spans.push({ text: line.slice(from) })
  return spans
}
