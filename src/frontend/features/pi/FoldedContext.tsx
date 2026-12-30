// Folded context: ranges of the conversation a harness folded into a summary in what the model sees. A closed fold hides its
// turns and stands as one row before the next shown turn; opening it brings its turns, or the rows of the folds it covers, back.
"use client"

import { FoldVertical } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import type { ThreadContextFold, ThreadItem } from "@/lib/client"
import { formatCount } from "@/lib/utils"
import { ContextRow } from "./ContextRow"

const CHARS_PER_TOKEN = 4

export interface FoldInfo {
  /** The fold's range: a later fold of the same range replaces the earlier one. */
  id: string
  title: string
  summary: string
  ledger: string[]
  /** The earlier folds this one covers, oldest first. */
  childIds: string[]
  parentId?: string
  /** Indices into the transcript's turns. */
  firstTurn: number
  lastTurn: number
  freedTokens: number | null
  /** Characters taken out of the context: the folded items minus what is kept. */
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

/** The estimated context before and after, as `~12k → 800 tok`; "" when nothing is known. */
function contextTokensLabel(freedTokens: number | null, freedChars: number, keptChars: number): string {
  const freed = freedTokens ?? (freedChars > 0 ? Math.round(freedChars / CHARS_PER_TOKEN) : null)
  if (freed === null) return ""
  const kept = Math.round(keptChars / CHARS_PER_TOKEN)
  return `~${formatCount(kept + freed)} → ${formatCount(kept)} tok`
}

/** Characters a tool call sent the model: its arguments and its result. */
function toolCallChars(item: Extract<ThreadItem, { kind: "toolCall" }>): number {
  return JSON.stringify(item.args ?? {}).length + (item.result?.shortened?.chars ?? item.result?.content.length ?? 0)
}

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
 * The folds of a transcript's `items`. `turnOfItem` gives the index of the turn each item sits in; a fold whose range names an
 * unknown item is left out.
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
      childIds: (fold.children ?? []).flatMap(register).filter((childId) => childId !== id),
      freedTokens: fold.freedTokens,
      freedChars: foldedChars - keptChars,
      keptChars,
    })
    return [id]
  }
  foldItems.forEach(register)

  for (const fold of folds.values()) for (const childId of fold.childIds) {
    const child = folds.get(childId)
    if (child) child.parentId = fold.id
  }
  const top = [...folds.values()].filter((fold) => !fold.parentId).sort((a, b) => a.firstTurn - b.firstTurn)
  return { folds, top }
}

/** The indices of the turns hidden while the folds `open` are open: a closed fold hides its range, an open one its closed children's. */
export function hiddenTurns(index: FoldIndex, open: ReadonlySet<string>): Set<number> {
  const hidden = new Set<number>()
  const walk = (fold: FoldInfo) => {
    if (!open.has(fold.id)) {
      for (let turn = fold.firstTurn; turn <= fold.lastTurn; turn++) hidden.add(turn)
      return
    }
    for (const childId of fold.childIds) {
      const child = index.folds.get(childId)
      if (child) walk(child)
    }
  }
  index.top.forEach(walk)
  return hidden
}

/**
 * The fold rows before the turn at each index, `turnCount` for after the last turn. A child's row shows only while its parent is
 * open, and before the parent's.
 */
export function foldRows(index: FoldIndex, open: ReadonlySet<string>, turnCount: number, hidden: ReadonlySet<number> = hiddenTurns(index, open)): Map<number, FoldInfo[]> {
  const rows = new Map<number, FoldInfo[]>()
  const add = (fold: FoldInfo) => {
    if (open.has(fold.id)) for (const childId of fold.childIds) {
      const child = index.folds.get(childId)
      if (child) add(child)
    }
    let at = fold.lastTurn + 1
    while (at < turnCount && hidden.has(at)) at++
    rows.set(at, [...(rows.get(at) ?? []), fold])
  }
  index.top.forEach(add)
  return rows
}

/** The ids of the folds to open so that the turn at index `turn` shows, outermost first. */
export function foldsCovering(index: FoldIndex, turn: number): string[] {
  const ids: string[] = []
  let level = index.top
  for (;;) {
    const fold = level.find((candidate) => candidate.firstTurn <= turn && turn <= candidate.lastTurn)
    if (!fold) return ids
    ids.push(fold.id)
    level = fold.childIds.flatMap((childId) => index.folds.get(childId) ?? [])
  }
}

/** One line while closed; open, it shows the fold's summary and ledger. */
export function FoldRow({ fold, open, onToggle }: { fold: FoldInfo; open: boolean; onToggle: (id: string) => void }) {
  const turns = fold.lastTurn - fold.firstTurn + 1
  const turnCount = `${turns} turn${turns === 1 ? "" : "s"}`
  const tokens = contextTokensLabel(fold.freedTokens, fold.freedChars, fold.keptChars)
  const label = ["Folded", fold.title, turnCount, tokens].filter(Boolean).join(" · ")
  return (
    <ContextRow icon={FoldVertical} label={label} open={open} onToggle={() => onToggle(fold.id)}>
      {fold.summary && <LaTeXMarkdown content={fold.summary} />}
      {fold.ledger.length > 0 && (
        <ul className="mt-1 list-disc pl-4">
          {fold.ledger.map((entry, position) => <li key={position}>{entry}</li>)}
        </ul>
      )}
    </ContextRow>
  )
}
