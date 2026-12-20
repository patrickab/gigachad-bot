// Folded context: ranges of the conversation a harness folded out of what the model sees, from the neutral `contextFolded`
// thread items (a harness with capability `contextFold`; Pi's pi-context-prune today). No harness is named: the transcript
// follows the items.
// - A fold names its range by item ids (`fromItemId`, `toItemId`, inclusive) and is placed on the turns holding them; an epoch
//   carries the earlier folds it covers as nested `children`, each also its own earlier `contextFolded` item
// - A fold's id is its range: a later fold of the same range (or an epoch's nested copy) replaces the earlier one
// - Provides the transcript's view of the agent's context: a closed fold hides its turns and is one row before the first turn
//   after it; opening it brings its turns back above the row (an epoch brings back its folds' rows and its own turns).
//   Used by `ThreadTranscript`
// - Invariant: a fold whose range is not in the transcript (an unknown item id) is left out, never placed approximately
// - Token counts as `before → after`: after is the summary and ledger, before adds `freedTokens`, else 4 characters per token
//   of the folded items (`contextTokensLabel` in `PrunedContext`)
"use client"

import { ChevronRight, FoldVertical } from "lucide-react"
import { Collapse } from "@/components/ui/Collapse"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import type { ThreadContextFold, ThreadItem } from "@/lib/client"
import { contextTokensLabel, holdInPlace, toolCallChars } from "./PrunedContext"

export interface FoldInfo {
  /** The fold's range, `<fromItemId>..<toItemId>`. */
  id: string
  title: string
  summary: string
  ledger: string[]
  /** Ids of the earlier folds this one covers, oldest first. */
  children: string[]
  parent?: string
  /** Turn indices (into the transcript's turns) of the fold's first and last turn. */
  firstTurn: number
  lastTurn: number
  freedTokens: number | null
  freedTokensEstimated: boolean
  /** Characters the fold took out of the context: its items minus its summary and ledger. */
  freedChars: number
  /** Characters the model still gets in their place: the summary and the ledger. */
  keptChars: number
}

export interface FoldIndex {
  folds: Map<string, FoldInfo>
  /** Top-level folds in transcript order. */
  top: FoldInfo[]
}

const EMPTY: FoldIndex = { folds: new Map(), top: [] }

/** Characters an item sent the model; items that are no model context count none. */
function itemChars(item: ThreadItem): number {
  switch (item.kind) {
    case "user":
    case "assistant":
    case "reasoning": return item.text.length
    case "toolCall": return toolCallChars(item)
    default: return 0
  }
}

/**
 * The folds of a transcript's `contextFolded` items, oldest first. `turnOfItem` gives the turn index each item id sits in;
 * a fold whose range names an item outside it is left out.
 */
export function foldIndex(items: readonly ThreadItem[], turnOfItem: ReadonlyMap<string, number>): FoldIndex {
  const foldItems = items.filter((item): item is Extract<ThreadItem, { kind: "contextFolded" }> => item.kind === "contextFolded")
  if (foldItems.length === 0) return EMPTY
  const positionOf = new Map(items.map((item, position) => [item.itemId, position]))
  const folds = new Map<string, FoldInfo>()

  const register = (fold: ThreadContextFold): string[] => {
    const firstTurn = turnOfItem.get(fold.fromItemId)
    const lastTurn = turnOfItem.get(fold.toItemId)
    const from = positionOf.get(fold.fromItemId)
    const to = positionOf.get(fold.toItemId)
    if (firstTurn === undefined || lastTurn === undefined || from === undefined || to === undefined) return []
    const ledger = fold.ledger ?? []
    const foldedChars = items.slice(from, to + 1).reduce((sum, item) => sum + itemChars(item), 0)
    const keptChars = fold.summary.length + ledger.join("\n").length
    const id = `${fold.fromItemId}..${fold.toItemId}`
    folds.delete(id)
    folds.set(id, {
      id, firstTurn, lastTurn, ledger,
      title: fold.title ?? "",
      summary: fold.summary,
      // A child with the fold's own range has the fold's id: listing it would make the fold its own parent.
      children: (fold.children ?? []).flatMap(register).filter((childId) => childId !== id),
      freedTokens: fold.freedTokens,
      freedTokensEstimated: fold.freedTokensEstimated === true,
      freedChars: foldedChars - keptChars,
      keptChars,
    })
    return [id]
  }
  foldItems.forEach(register)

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

/** A fold's row: one line while closed; open, its summary and ledger, with its turns (or its children's rows) back above it. */
export function FoldRow({ fold, open, onToggle }: { fold: FoldInfo; open: boolean; onToggle: (id: string) => void }) {
  const turns = fold.lastTurn - fold.firstTurn + 1
  const turnCount = `${turns} turn${turns === 1 ? "" : "s"}`
  const tokens = contextTokensLabel(fold.freedTokens, fold.freedChars, fold.keptChars)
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
              {fold.ledger.map((entry, position) => <li key={position}>{entry}</li>)}
            </ul>
          )}
        </div>
      </Collapse>
    </div>
  )
}
