// The factory's card (contract `cards`, version 1): the readable form of a factory notice or `factory` tool result,
// computed by the factory and drawn as it is. Unknown fields are dropped, malformed entries skipped.

import { isRecord } from "@/lib/utils"

export const CARD_KINDS = ["wave", "task", "scout", "proof", "contract", "decision", "action"] as const
export const SEVERITIES = ["blocker", "major", "minor"] as const

export type FactoryCardKind = (typeof CARD_KINDS)[number]
export type FindingSeverity = (typeof SEVERITIES)[number]

export interface FactoryCardRow { label: string; text: string }
export interface FactoryCardFinding { severity: FindingSeverity; file?: string; line?: number; text: string }

export interface FactoryCard {
  v: 1
  kind: FactoryCardKind
  /** attention: it needs a ruling (a question, rejected, blocked, can never start, failing). */
  tone: "attention" | "quiet"
  title: string
  tag?: string
  id?: string
  state?: string
  /** Cents. */
  cost?: number
  progress?: { done: number; total: number }
  rows?: FactoryCardRow[]
  findings?: FactoryCardFinding[]
  /** Markdown. */
  text?: string
  /** The notice key of the card this one answers (a decision). */
  answers?: string
}

const isString = (value: unknown): value is string => typeof value === "string"
const isNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value)
const includes = <T extends string>(values: readonly T[], value: unknown): value is T => values.includes(value as T)

function row(value: unknown): FactoryCardRow | null {
  return isRecord(value) && isString(value.label) && isString(value.text) ? { label: value.label, text: value.text } : null
}

function finding(value: unknown): FactoryCardFinding | null {
  if (!isRecord(value) || !includes(SEVERITIES, value.severity) || !isString(value.text)) return null
  return {
    severity: value.severity,
    text: value.text,
    ...(isString(value.file) && { file: value.file }),
    ...(isNumber(value.line) && { line: value.line }),
  }
}

function list<T>(value: unknown, item: (entry: unknown) => T | null): T[] | undefined {
  if (!Array.isArray(value)) return undefined
  return value.map(item).filter((entry): entry is T => entry !== null)
}

/** The card in `details.card`, or null when there is none of version 1. */
export function factoryCard(details: unknown): FactoryCard | null {
  const card = isRecord(details) ? details.card : undefined
  if (!isRecord(card) || card.v !== 1 || !includes(CARD_KINDS, card.kind) || !isString(card.title)) return null
  const progress = card.progress
  return {
    v: 1,
    kind: card.kind,
    tone: card.tone === "attention" ? "attention" : "quiet",
    title: card.title,
    ...(isString(card.tag) && { tag: card.tag }),
    ...(isString(card.id) && { id: card.id }),
    ...(isString(card.state) && { state: card.state }),
    ...(isNumber(card.cost) && { cost: card.cost }),
    ...(isRecord(progress) && isNumber(progress.done) && isNumber(progress.total) && { progress: { done: progress.done, total: progress.total } }),
    ...(Array.isArray(card.rows) && { rows: list(card.rows, row) }),
    ...(Array.isArray(card.findings) && { findings: list(card.findings, finding) }),
    ...(isString(card.text) && { text: card.text }),
    ...(isString(card.answers) && { answers: card.answers }),
  }
}

/** The wave id (prefix) an orchestrator-question card asks for, null for any other card. */
export function orchestratorQuestionWave(card: FactoryCard): string | null {
  const asksForMessage = card.rows?.some((entry) => entry.label === "next" && entry.text === "waves.message") ?? false
  return card.kind === "wave" && card.id !== undefined && asksForMessage ? card.id : null
}

export const CHANGE_KINDS = ["added", "changed", "removed"] as const
export type FactoryCardChangeKind = (typeof CHANGE_KINDS)[number]
/** One changed part of a contract: `place` is the row's text (`<path>` or `<path> · <section>`), shown as it is. */
export interface FactoryCardChange { kind: FactoryCardChangeKind; place: string; old?: string; new?: string }
/** A card's rows split into the contract changes and the rows that are none, both in the card's order. */
export interface FactoryCardBody { changes: FactoryCardChange[]; rows: FactoryCardRow[] }

/** The contract changes of `card` (a change row, then its `old` and `new` rows) and its remaining rows. */
export function cardBody(card: FactoryCard): FactoryCardBody {
  const cardRows = rowsWithoutPoints(card)
  if (card.kind !== "contract") return { changes: [], rows: cardRows }
  const changes: FactoryCardChange[] = []
  const rows: FactoryCardRow[] = []
  let index = 0
  while (index < cardRows.length) {
    const { label, text } = cardRows[index++]
    if (!includes(CHANGE_KINDS, label)) {
      rows.push({ label, text })
      continue
    }
    const change: FactoryCardChange = { kind: label, place: text }
    if (cardRows[index]?.label === "old") change.old = cardRows[index++].text
    if (cardRows[index]?.label === "new") change.new = cardRows[index++].text
    changes.push(change)
  }
  return { changes, rows }
}

/** The counts a card carries in its rows `minors` and `open points`; null = the card does not say. */
export interface FactoryCardPoints { fixed: number | null; left: number | null; open: number; planOpen: number | null }

const OPEN_POINTS_LABEL = "open points"
const MINORS_LABEL = "minors"
const OPEN_COUNT = /^(\d+)/
const PLAN_OPEN_COUNT = /(\d+) in the plan/
const MINORS_COUNTS = /^fixed (\d+), left (\d+)$/

const rowText = (card: FactoryCard, label: string) => card.rows?.find((cardRow) => cardRow.label === label)?.text

/** The card's points, or null when it has no row `open points` whose text starts with a count. */
export function cardPoints(card: FactoryCard): FactoryCardPoints | null {
  const openMatch = OPEN_COUNT.exec(rowText(card, OPEN_POINTS_LABEL) ?? "")
  if (!openMatch) return null
  const planOpenMatch = PLAN_OPEN_COUNT.exec(rowText(card, OPEN_POINTS_LABEL) ?? "")
  const minorsMatch = MINORS_COUNTS.exec(rowText(card, MINORS_LABEL) ?? "")
  return {
    fixed: minorsMatch ? Number(minorsMatch[1]) : null,
    left: minorsMatch ? Number(minorsMatch[2]) : null,
    open: Number(openMatch[1]),
    planOpen: planOpenMatch ? Number(planOpenMatch[1]) : null,
  }
}

/** The card's rows without those `cardPoints` read, so the counts are not shown twice. */
function rowsWithoutPoints(card: FactoryCard): FactoryCardRow[] {
  const cardRows = card.rows ?? []
  const points = cardPoints(card)
  if (!points) return cardRows
  const isMinorsRead = points.fixed !== null
  return cardRows.filter((cardRow) => cardRow.label !== OPEN_POINTS_LABEL && !(isMinorsRead && cardRow.label === MINORS_LABEL))
}

/** What a transcript's factory events say about rulings: the keys of its notices with a card. */
export interface FactoryRulings {
  notices: ReadonlySet<string>
}

interface EventLike { role: string; customType?: string; details?: unknown }

/** The rulings of `messages` (a Pi transcript's). */
export function factoryRulings(messages: readonly EventLike[]): FactoryRulings {
  const notices = new Set<string>()
  for (const message of messages) {
    if (message.role !== "custom" || message.customType !== "factory-notice") continue
    const card = factoryCard(message.details)
    const key = isRecord(message.details) && isString(message.details.key) ? message.details.key : null
    if (card && key !== null) notices.add(key)
  }
  return { notices }
}
