// Folded context: finished conversation topics pi-context-prune folded out of what the model sees (`~/git/pi-context-prune`).
// - Consumes its `context-fold` messages, which a thread (`threadFoldIndex`) carries as Pi harness items `custom/context-fold`.
//   `details.folds` holds every fold of one call (older sessions: one fold as `details`); a later fold with the same id
//   replaces an earlier one. A fold names its turns by user-message number on the branch (`fromTurn`, `toTurn`, from 1), its
//   title, summary and ledger; an epoch (`kind: "epoch"`) lists the folds it covers in `children`. The thread keeps every
//   folded turn whole
// - A fold without a turn range (older pi-context-prune output) is `unplaced`: its row shows where its item sits, without a
//   turn count, and hides no turns
// - Provides the transcript's view of the agent's context: a closed fold hides its turns and is one row before the first turn
//   after it; opening it brings its turns back above the row (an epoch brings back its folds' rows and its own turns).
//   Used by `ThreadTranscript`
// - Invariant: a fold whose turns are not on the branch (unknown number) is left out, never placed approximately
// - Importing this module registers the thread's fold item to render nothing: its row stands in for it
"use client"

import { ChevronRight, FoldVertical } from "lucide-react"
import { Collapse } from "@/components/ui/Collapse"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { registerItemRenderer, type HarnessItem } from "@/features/threads/renderers"
import type { ThreadItem } from "@/features/threads/types"
import { isRecord } from "@/lib/utils"
import { formatCount } from "./contextUsage"
import { holdInPlace, useCharsPerToken } from "./PrunedContext"

export const FOLD_TYPE = "context-fold"

/** What a fold's row shows; an unplaced fold (no turn range) has only this. */
export interface FoldContent {
  id: string
  kind: "qa" | "epoch"
  title: string
  summary: string
  /** The ledger without entries a later fold superseded. */
  ledger: { id: string; text: string }[]
  children: string[]
  beforeChars: number
  afterChars: number
}

export interface FoldInfo extends FoldContent {
  parent?: string
  /** Turn indices (into the transcript's turns) of the fold's first and last turn. */
  firstTurn: number
  lastTurn: number
}

export interface FoldIndex {
  folds: Map<string, FoldInfo>
  /** Top-level folds in transcript order. */
  top: FoldInfo[]
}

const EMPTY: FoldIndex = { folds: new Map(), top: [] }

const strings = (value: unknown): string[] => (Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [])
const number = (value: unknown): number => (typeof value === "number" ? value : 0)

/** The folds of a thread: placed ones, and per fold item id the folds it holds that name no turns. */
export interface ThreadFoldIndex extends FoldIndex {
  unplaced: ReadonlyMap<string, FoldContent[]>
}

/** The first and last turn index a fold's details name: `off-branch` when they are not on this branch, `none` when it names none. */
type TurnRange = (details: Record<string, unknown>) => { firstTurn: number; lastTurn: number } | "off-branch" | "none"

/** A fold without a turn range, by the position of its message in the details `buildFoldIndex` got. */
interface UnplacedFold {
  messageIndex: number
  fold: FoldContent
}

const THREAD_FOLD_TYPE = `custom/${FOLD_TYPE}`

function isThreadFold(item: ThreadItem): item is HarnessItem {
  return item.kind === "harness" && item.harness === "pi" && item.type === THREAD_FOLD_TYPE
}

/**
 * The folds of a thread's `custom/context-fold` items. `promptTurns` holds, per user message in order, the index of the turn it
 * opens; a fold naming a user message past them is from another branch and left out.
 */
export function threadFoldIndex(items: readonly ThreadItem[], promptTurns: readonly number[]): ThreadFoldIndex {
  const foldItems = items.filter(isThreadFold)
  const foldDetails = foldItems.map((item) => (isRecord(item.payload) ? item.payload.details : undefined))
  const { index, unplaced } = buildFoldIndex(foldDetails, (details) => {
    if (typeof details.fromTurn !== "number" || typeof details.toTurn !== "number") return "none"
    const firstTurn = promptTurns[details.fromTurn - 1]
    const lastTurn = promptTurns[details.toTurn - 1]
    return firstTurn === undefined || lastTurn === undefined ? "off-branch" : { firstTurn, lastTurn }
  })
  const unplacedByItem = new Map<string, FoldContent[]>()
  for (const { messageIndex, fold } of unplaced) {
    const itemId = foldItems[messageIndex].itemId
    unplacedByItem.set(itemId, [...(unplacedByItem.get(itemId) ?? []), fold])
  }
  return { ...index, unplaced: unplacedByItem }
}

/** The folds of every fold message's `details`, oldest message first, placed on turns by `turnRange`. */
function buildFoldIndex(foldMessageDetails: readonly unknown[], turnRange: TurnRange): { index: FoldIndex; unplaced: UnplacedFold[] } {
  const byId = new Map<string, { details: Record<string, unknown>; messageIndex: number }>()
  foldMessageDetails.forEach((details, messageIndex) => {
    const batch = isRecord(details) && Array.isArray(details.folds) ? details.folds : [details]
    for (const fold of batch) {
      if (!isRecord(fold) || typeof fold.id !== "string") continue
      byId.delete(fold.id)
      byId.set(fold.id, { details: fold, messageIndex })
    }
  })
  const raw: FoldInfo[] = []
  const rawUnplaced: UnplacedFold[] = []
  const superseded = new Set<string>()
  for (const { details, messageIndex } of byId.values()) {
    if (typeof details.id !== "string") continue
    const range = turnRange(details)
    if (range === "off-branch") continue
    const fullLedger = Array.isArray(details.ledger)
      ? details.ledger.flatMap((entry) => (isRecord(entry) && typeof entry.id === "string" && typeof entry.text === "string" ? [{ id: entry.id, text: entry.text }] : []))
      : []
    for (const id of strings(details.supersedes)) superseded.add(id)
    const content: FoldContent = {
      id: details.id,
      kind: details.kind === "epoch" ? "epoch" : "qa",
      title: typeof details.title === "string" ? details.title : "",
      summary: typeof details.summary === "string" ? details.summary : "",
      ledger: fullLedger,
      children: strings(details.children),
      beforeChars: number(details.beforeChars),
      afterChars: number(details.afterChars),
    }
    if (range === "none") rawUnplaced.push({ messageIndex, fold: content })
    else raw.push({ ...content, ...range })
  }
  const withoutSuperseded = <Fold extends FoldContent>(fold: Fold): Fold => ({ ...fold, ledger: fold.ledger.filter((entry) => !superseded.has(entry.id)) })
  const unplaced = rawUnplaced.map(({ messageIndex, fold }) => ({ messageIndex, fold: withoutSuperseded(fold) }))
  if (raw.length === 0) return { index: EMPTY, unplaced }
  const folds = new Map<string, FoldInfo>()
  for (const fold of raw) folds.set(fold.id, withoutSuperseded(fold))
  for (const fold of folds.values()) for (const child of fold.children) {
    const inner = folds.get(child)
    if (inner) inner.parent = fold.id
  }
  const top = [...folds.values()].filter((fold) => !fold.parent).sort((a, b) => a.firstTurn - b.firstTurn)
  return { index: { folds, top }, unplaced }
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

// A thread's fold item stands in no place of its own: its row shows before the first turn after the turns it folds
registerItemRenderer({ harness: "pi", type: THREAD_FOLD_TYPE }, () => null)

/** A fold's row: one line while closed; open, its summary and ledger, with its turns back above it. An unplaced fold counts no turns. */
export function FoldRow({ fold, open, onToggle }: { fold: FoldInfo | FoldContent; open: boolean; onToggle: (id: string) => void }) {
  const ratio = useCharsPerToken()
  const turns = "firstTurn" in fold ? fold.lastTurn - fold.firstTurn + 1 : undefined
  const turnCount = turns === undefined ? "" : `${turns} turn${turns === 1 ? "" : "s"}`
  const tokens = fold.beforeChars > 0
    ? `${formatCount(Math.round(fold.beforeChars / ratio))} → ${formatCount(Math.round(fold.afterChars / ratio))} tok`
    : ""
  const label = ["Folded", fold.title, turnCount, tokens].filter(Boolean).join(" · ")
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
