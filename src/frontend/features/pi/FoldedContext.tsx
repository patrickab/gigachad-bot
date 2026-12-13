"use client"

/**
 * Folded context: finished conversation topics pi-context-prune folded out of what the model sees (`~/git/pi-context-prune`).
 *
 * - Consumes its `context-fold` messages (hidden in Pi). `details.folds` holds every fold of one call (older sessions: one
 *   fold as `details`); a later fold with the same id replaces an earlier one. A fold names its first and last user message
 *   by timestamp, its title, summary and ledger; an epoch (`kind: "epoch"`) lists the folds it covers in `children`. The
 *   session keeps every folded turn whole
 * - Provides the transcript's view of the agent's context: a closed fold hides its turns and is one row before the first turn
 *   after it; opening it brings its turns back above the row (an epoch brings back its folds' rows and its own turns)
 */

import { ChevronRight, FoldVertical } from "lucide-react"
import { Collapse } from "@/components/ui/Collapse"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { isRecord } from "@/lib/utils"
import { formatCount } from "./contextUsage"
import { holdInPlace, useCharsPerToken } from "./PrunedContext"
import type { Turn } from "./transcript"
import type { AgentMessage, CustomMessage } from "./types"

export const FOLD_TYPE = "context-fold"

export interface FoldInfo {
  id: string
  kind: "qa" | "epoch"
  title: string
  summary: string
  /** The ledger without entries a later fold superseded. */
  ledger: { id: string; text: string }[]
  children: string[]
  parent?: string
  /** Turn indices (into the transcript's turns) of the fold's first and last turn. */
  firstTurn: number
  lastTurn: number
  beforeChars: number
  afterChars: number
}

export interface FoldIndex {
  folds: Map<string, FoldInfo>
  /** Top-level folds in transcript order. */
  top: FoldInfo[]
}

const EMPTY: FoldIndex = { folds: new Map(), top: [] }

const strings = (value: unknown): string[] => (Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [])
const number = (value: unknown): number => (typeof value === "number" ? value : 0)

/** The folds on this branch: a fold whose user messages are not in `messages` is from another branch and left out. */
export function foldIndex(messages: readonly AgentMessage[], turns: readonly Turn[]): FoldIndex {
  const turnAt = new Map<number, number>()
  turns.forEach((turn, index) => {
    const message = messages[turn.start]
    if (message?.role === "user") turnAt.set(message.timestamp, index)
  })
  const byId = new Map<string, Record<string, unknown>>()
  for (const message of messages) {
    if (message.role !== "custom" || (message as CustomMessage).customType !== FOLD_TYPE) continue
    const details = (message as CustomMessage).details
    const batch = isRecord(details) && Array.isArray(details.folds) ? details.folds : [details]
    for (const fold of batch) {
      if (!isRecord(fold) || typeof fold.id !== "string") continue
      byId.delete(fold.id)
      byId.set(fold.id, fold)
    }
  }
  const raw: FoldInfo[] = []
  const superseded = new Set<string>()
  for (const details of byId.values()) {
    if (typeof details.id !== "string") continue
    const firstTurn = turnAt.get(number(details.fromTs))
    const lastTurn = turnAt.get(number(details.toTs))
    if (firstTurn === undefined || lastTurn === undefined) continue
    const fullLedger = Array.isArray(details.ledger)
      ? details.ledger.flatMap((entry) => (isRecord(entry) && typeof entry.id === "string" && typeof entry.text === "string" ? [{ id: entry.id, text: entry.text }] : []))
      : []
    for (const id of strings(details.supersedes)) superseded.add(id)
    raw.push({
      id: details.id,
      kind: details.kind === "epoch" ? "epoch" : "qa",
      title: typeof details.title === "string" ? details.title : "",
      summary: typeof details.summary === "string" ? details.summary : "",
      ledger: fullLedger,
      children: strings(details.children),
      firstTurn,
      lastTurn,
      beforeChars: number(details.beforeChars),
      afterChars: number(details.afterChars),
    })
  }
  if (raw.length === 0) return EMPTY
  const folds = new Map<string, FoldInfo>()
  for (const fold of raw) folds.set(fold.id, { ...fold, ledger: fold.ledger.filter((entry) => !superseded.has(entry.id)) })
  for (const fold of folds.values()) for (const child of fold.children) {
    const inner = folds.get(child)
    if (inner) inner.parent = fold.id
  }
  const top = [...folds.values()].filter((fold) => !fold.parent).sort((a, b) => a.firstTurn - b.firstTurn)
  return { folds, top }
}

/** Turn indices hidden while the folds in `open` are open: a closed fold hides its range, an open one only its closed children's. */
export function hiddenTurns(index: FoldIndex, open: ReadonlySet<string>): Set<number> {
  const hidden = new Set<number>()
  const walk = (fold: FoldInfo) => {
    if (!open.has(fold.id)) {
      for (let turn = fold.firstTurn; turn <= fold.lastTurn; turn++) hidden.add(turn)
      return
    }
    for (const child of fold.children) {
      const inner = index.folds.get(child)
      if (inner) walk(inner)
    }
  }
  index.top.forEach(walk)
  return hidden
}

/**
 * The fold rows to show before each turn index: the first shown turn after a fold's range, `turnCount` for after the last.
 * Top-level folds always, a child only while its parent is open; an inner row comes before its outer one.
 */
export function foldRows(index: FoldIndex, open: ReadonlySet<string>, turnCount: number, hidden: ReadonlySet<number> = hiddenTurns(index, open)): Map<number, FoldInfo[]> {
  const rows = new Map<number, FoldInfo[]>()
  const add = (fold: FoldInfo) => {
    if (open.has(fold.id)) for (const child of fold.children) {
      const inner = index.folds.get(child)
      if (inner) add(inner)
    }
    let at = fold.lastTurn + 1
    while (at < turnCount && hidden.has(at)) at++
    rows.set(at, [...(rows.get(at) ?? []), fold])
  }
  index.top.forEach(add)
  return rows
}

/** The folds to open so turn `turn` shows, outermost first. */
export function foldsCovering(index: FoldIndex, turn: number): string[] {
  const ids: string[] = []
  let level = index.top
  for (;;) {
    const fold = level.find((candidate) => candidate.firstTurn <= turn && turn <= candidate.lastTurn)
    if (!fold) return ids
    ids.push(fold.id)
    level = fold.children.flatMap((child) => index.folds.get(child) ?? [])
  }
}

/** A fold's row: one line while closed; open, its summary and ledger, with its turns back above it. */
export function FoldRow({ fold, open, onToggle }: { fold: FoldInfo; open: boolean; onToggle: (id: string) => void }) {
  const ratio = useCharsPerToken()
  const turns = fold.lastTurn - fold.firstTurn + 1
  const tokens = fold.beforeChars > 0
    ? `${formatCount(Math.round(fold.beforeChars / ratio))} → ${formatCount(Math.round(fold.afterChars / ratio))} tok`
    : ""
  const label = ["Folded", fold.title, `${turns} turn${turns === 1 ? "" : "s"}`, tokens].filter(Boolean).join(" · ")
  return (
    <div className="my-2 border-y border-dashed border-divider py-1 text-xs text-ink-muted" data-fold={fold.id}>
      <button
        type="button"
        aria-expanded={open}
        onClick={(event) => {
          holdInPlace(event.currentTarget)
          onToggle(fold.id)
        }}
        className="flex items-center gap-1.5 rounded px-1 py-0.5 text-left hover:text-ink focus-visible:outline focus-visible:outline-1"
      >
        <FoldVertical size={12} aria-hidden="true" className="shrink-0" />
        <ChevronRight size={12} aria-hidden="true" className={open ? "shrink-0 rotate-90 transition-transform" : "shrink-0 transition-transform"} />
        {label}
      </button>
      <Collapse open={open}>
        <div className="mt-1 pl-5">
          {fold.summary && <div className="text-ink-muted"><LaTeXMarkdown content={fold.summary} /></div>}
          {fold.ledger.length > 0 && (
            <ul className="mt-1 list-disc pl-4 text-ink-muted">
              {fold.ledger.map((entry) => <li key={entry.id}>{entry.text}</li>)}
            </ul>
          )}
        </div>
      </Collapse>
    </div>
  )
}
