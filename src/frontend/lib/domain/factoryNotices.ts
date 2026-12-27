// Reads the factory's notices out of the text its tool server wakes a thread with, which is written for the agent.
// - Consumes the text of a `contextInjected` item from the tool server `factory`: notices parted by a blank line, each
//   `factory: <title>  id <id>  <state>  <n/m done>  <$cost>`, then at most one indented line of facts (`why:`, `failing:`), then a
//   text sent verbatim (a question, message or report), then at most one indented line of `next:` and `details:`
// - Only a line's place makes it one of these: a verbatim text may hold the same words, and none of its lines may get lost
// - Provides `factoryNoticesOf` (null for any other injection), `factoryNoticesLabel`, the one line they show closed, and
//   `hasWaveSummary`: the body of a merged wave's notice is its summary for the user, which every view shows without a click
// - `next` and `details` name the agent's commands, so they are left out: people cannot run them from a transcript
// - A line it does not know stays in the body: a changed format shows too much, never too little

import type { ThreadItem } from "./threads"

type InjectedContextItem = Extract<ThreadItem, { kind: "contextInjected" }>

export interface FactoryNotice {
  title: string
  id?: string
  /** Short facts beside the title: state, progress, cost, open points. */
  facts: string[]
  /** The line of facts below the title, under its first label; plain text. */
  rows: { label: string; text: string }[]
  /** Markdown; empty when the notice is only its title. */
  body: string
  /** Its title is not one of those that only inform. */
  needsAttention: boolean
}

const PREFIX = "factory: "
const NOTICE_BREAK = /\n\n(?=factory: )/
/** What the agent should do with it, at the title's end. */
const AGENT_ORDER = /: (?:answer it with [\w.]+|route it)$/
const MERGED_WAVE_TITLE = /^wave \S+ was merged$/
/** The titles that only inform. Any other needs attention, so a title the factory adds later is shown too early, never hidden. */
const QUIET_TITLES = [
  MERGED_WAVE_TITLE,
  /^wave \S+ was cancelled$/,
  /^(?:wave|task) \S+ was interrupted; retried once$/,
  /^wave \S+ retried by the factory: /,
  /^the reviewer of wave \S+ (?:notes(?: \(reviewing task \S+\))?|started (?:a|\d+) fix tasks?)$/,
  /^contract \S+ (?:changed$|was changed by another session: )/,
  /^message from .+ to (?:your plan \S+|the planner)$/,
  /^scout \S+ reported$/,
  /^the gates of \S+ pass(?:, flaky)?$/,
  /^the architect of \S+ wrote the contracts$/,
  /^plan \S+ landed$/,
  /^hooks\.after_land of .+ exited 0$/,
  /^(?:plan \S+|\S+ at \w+) pushed$/,
  /^\S+ moved: /,
  /^\S+ of plan \S+ has no builds-on link to /,
  /^the code of wave \S+ lands with plan /,
  /^(?:plan \S+|work without a plan): \d+ notices? of states before your last turn/,
]
/** The labels `brief()` of packages/agent-factory writes first in its line of facts. */
const FACTS_LINE = /^ {2}(why|landing|interrupted tasks|gates failed|failing test|failing|error): (.*)$/
const ENDING_LINE = /^ {2}(?:next|details): /
const AGENT_FIELD = /^(?:next|details): /
const OPEN_POINTS = /^open points: (\d+)/

function factOf(field: string, title: string): string | null {
  const openPoints = OPEN_POINTS.exec(field)
  if (openPoints) return openPoints[1] === "0" ? null : `${openPoints[1]} open points`
  // "was merged ... merged": the title says it already
  return AGENT_FIELD.test(field) || title.includes(field) ? null : field
}

/** Labelled paragraphs ("Problem: …") on lines of their own: Markdown would join them. Fenced code stays as it is. */
function bodyMarkdown(lines: string[]): string {
  let fence: string | null = null
  return lines
    .map((line) => {
      const mark = /^\s*(`{3,}|~{3,})/.exec(line)?.[1]
      if (mark && fence === null) fence = mark
      else if (mark && fence !== null && mark.startsWith(fence)) fence = null
      if (mark || fence !== null) return line
      return line.replace(/^([A-Z][a-z]+):(?: (.*))?$/, (_, label: string, text?: string) => (text ? `\n**${label}:** ${text}` : `\n**${label}:**\n`))
    })
    .join("\n")
    .trim()
}

/** The lines of one notice by their place in it. */
function linesOf(text: string) {
  const [head, ...body] = text.trimEnd().split("\n")
  const isEnded = body.length > 0 && ENDING_LINE.test(body[body.length - 1])
  if (isEnded) body.pop()
  const facts = body.length > 0 ? FACTS_LINE.exec(body[0]) : null
  if (facts) body.shift()
  return { head, facts, body, isEnded }
}

/** The texts of the notices. A verbatim text always has an ending line, so a "factory: …" paragraph before it belongs to that text. */
function noticeTexts(text: string): string[] {
  const texts: string[] = []
  for (const part of text.split(NOTICE_BREAK)) {
    const previous = texts[texts.length - 1]
    if (previous !== undefined && isOpenVerbatim(previous)) texts[texts.length - 1] = `${previous}\n\n${part}`
    else texts.push(part)
  }
  return texts
}

const VERBATIM_HEAD = /^factory: (?:message from|scout) |  id /

/** Whether the notice's verbatim text goes on after `text`. Notices of a plan have no id and may lack the ending line. */
function isOpenVerbatim(text: string): boolean {
  const { head, body, isEnded } = linesOf(text)
  return !isEnded && body.length > 0 && VERBATIM_HEAD.test(head)
}

function noticeOf(text: string): FactoryNotice {
  const { head, facts, body } = linesOf(text)
  const [rawTitle, ...fields] = head.slice(PREFIX.length).split(/ {2,}/).flatMap((part, index) => (index === 0 ? [part] : part.split(" · ")))
  const title = rawTitle.replace(AGENT_ORDER, "")
  const idField = fields.find((field) => field.startsWith("id "))
  return {
    title,
    ...(idField && { id: idField.slice("id ".length) }),
    facts: fields.filter((field) => field !== idField).flatMap((field) => factOf(field, title) ?? []),
    rows: facts ? [{ label: facts[1], text: facts[2] }] : [],
    body: bodyMarkdown(body),
    needsAttention: !QUIET_TITLES.some((quiet) => quiet.test(title)),
  }
}

/** The notices of an injection by the factory's tool server; null for any other injection. */
export function factoryNoticesOf({ source, text }: Pick<InjectedContextItem, "source" | "text">): FactoryNotice[] | null {
  if (source.kind !== "toolServer" || source.server !== "factory" || !text.startsWith(PREFIX)) return null
  return noticeTexts(text).map(noticeOf)
}

/** Whether the notice's body is a merged wave's summary, written for the user. */
export function hasWaveSummary(notice: FactoryNotice): boolean {
  return MERGED_WAVE_TITLE.test(notice.title) && notice.body !== ""
}

/** The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the newest. */
export function factoryNoticesLabel(notices: readonly FactoryNotice[]): string {
  const shown = notices.findLast((notice) => notice.needsAttention) ?? notices[notices.length - 1]
  return notices.length === 1 ? shown.title : `${notices.length} factory updates · ${shown.title}`
}
