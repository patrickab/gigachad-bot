// Pruned context: tool calls a harness replaced by a summary in what the model sees. A pruned call is hidden in its answer while
// its summary row is closed, and shown boxed in its place while the row is open.
"use client"

import { createContext, useContext, useMemo, useSyncExternalStore, type ReactNode } from "react"
import { ArrowUp, Scissors } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import type { ThreadItem } from "@/lib/client"
import { formatCount } from "@/lib/utils"
import { ContextRow } from "./ContextRow"

export type PrunedItem = Extract<ThreadItem, { kind: "contextPruned" }>

const CHARS_PER_TOKEN = 4

/** What a pruned call still sends: `{}` for its arguments and `[pruned]` for its result. */
const STUB_CHARS = "{}[pruned]".length
/** The tool that prunes: its call belongs to the summary after it. */
const PRUNE_TOOL = "context_prune"

export interface PrunedSummaryInfo {
  text: string
  callCount: number
  /** How many answers of the transcript hold its calls. */
  answerCount: number
  /** The id of its first call still in the transcript. */
  firstCall?: string
  freedTokens: number | null
  /** Characters taken out of the context: the calls minus what is kept. */
  freedChars: number
  /** Characters the model still gets in their place: the summary and the stubs. */
  keptChars: number
}

export interface PrunedIndex {
  /** The summary's item id by the id of each call it covers. */
  summaryIdByCall: ReadonlyMap<string, string>
  /** By the summary's item id. */
  summaries: ReadonlyMap<string, PrunedSummaryInfo>
}

const EMPTY_INDEX: PrunedIndex = { summaryIdByCall: new Map(), summaries: new Map() }

/** The estimated context before and after, as `~12k → 800 tok`; "" when nothing is known. */
export function contextTokensLabel(freedTokens: number | null, freedChars: number, keptChars: number): string {
  const freed = freedTokens ?? (freedChars > 0 ? Math.round(freedChars / CHARS_PER_TOKEN) : null)
  if (freed === null) return ""
  const kept = Math.round(keptChars / CHARS_PER_TOKEN)
  return `~${formatCount(kept + freed)} → ${formatCount(kept)} tok`
}

/** Characters a tool call sent the model: its arguments and its result. */
export function toolCallChars(item: Extract<ThreadItem, { kind: "toolCall" }>): number {
  return JSON.stringify(item.args ?? {}).length + (item.result?.shortened?.chars ?? item.result?.content.length ?? 0)
}

export function prunedIndex(turns: readonly { items: readonly ThreadItem[] }[]): PrunedIndex {
  const summaries = turns.flatMap((turn) => turn.items.filter((item): item is PrunedItem => item.kind === "contextPruned"))
  if (summaries.length === 0) return EMPTY_INDEX
  const summaryIdByCall = new Map<string, string>()
  for (const summary of summaries) for (const callId of summary.callIds) summaryIdByCall.set(callId, summary.itemId)

  const turnIndexByCall = new Map<string, number>()
  const sentCharsByCall = new Map<string, number>()
  const pruneCallOwners = new Map<string, string>()
  let pruneCall: string | undefined
  turns.forEach((turn, turnIndex) => {
    for (const item of turn.items) {
      if (item.kind === "contextPruned") {
        if (pruneCall) pruneCallOwners.set(pruneCall, item.itemId)
        pruneCall = undefined
        continue
      }
      if (item.kind !== "toolCall") continue
      if (item.toolName === PRUNE_TOOL) pruneCall = item.callId
      if (!summaryIdByCall.has(item.callId)) continue
      turnIndexByCall.set(item.callId, turnIndex)
      sentCharsByCall.set(item.callId, toolCallChars(item))
    }
  })
  // Last: a prune call belongs to the summary it wrote, even once a later prune covers it
  for (const [callId, summaryId] of pruneCallOwners) summaryIdByCall.set(callId, summaryId)

  const infos = new Map<string, PrunedSummaryInfo>()
  for (const summary of summaries) {
    const present = summary.callIds.filter((callId) => turnIndexByCall.has(callId))
    const sentChars = summary.callIds.reduce((sum, callId) => sum + (sentCharsByCall.get(callId) ?? 0), 0)
    const keptChars = summary.summary.length + summary.callIds.length * STUB_CHARS
    infos.set(summary.itemId, {
      text: summary.summary,
      callCount: summary.callIds.length,
      answerCount: new Set(present.map((callId) => turnIndexByCall.get(callId))).size,
      firstCall: present[0],
      freedTokens: summary.freedTokens,
      freedChars: sentChars - keptChars,
      keptChars,
    })
  }
  return { summaryIdByCall, summaries: infos }
}

/** A pruned call as an answer shows it: hidden while its summary is closed, boxed while open. */
export interface PrunedState {
  summaryId: string
  open: boolean
}

export interface PrunedStore {
  subscribe: (onChange: () => void) => () => void
  index: () => PrunedIndex
  setIndex: (index: PrunedIndex) => void
  isOpen: (summaryId: string) => boolean
  toggle: (summaryId: string) => void
  /** Scrolls to a call in its answer, opening the turn. */
  reveal: (callId: string) => void
  setReveal: (reveal: (callId: string) => void) => void
}

export function createPrunedStore(): PrunedStore {
  let index = EMPTY_INDEX
  let open: ReadonlySet<string> = new Set()
  let reveal: (callId: string) => void = () => {}
  const listeners = new Set<() => void>()
  const notify = () => { for (const listener of listeners) listener() }
  return {
    subscribe: (onChange) => {
      listeners.add(onChange)
      return () => { listeners.delete(onChange) }
    },
    index: () => index,
    setIndex: (next) => {
      index = next
      notify()
    },
    isOpen: (summaryId) => open.has(summaryId),
    toggle: (summaryId) => {
      const next = new Set(open)
      if (!next.delete(summaryId)) next.add(summaryId)
      open = next
      notify()
    },
    reveal: (callId) => reveal(callId),
    setReveal: (next) => { reveal = next },
  }
}

const PrunedContext = createContext<PrunedStore>(createPrunedStore())

export function PrunedProvider({ store, children }: { store: PrunedStore; children: ReactNode }) {
  return <PrunedContext.Provider value={store}>{children}</PrunedContext.Provider>
}

/**
 * The state of the pruned ones among `callIds`, by call id. Re-renders only when one of these calls changes.
 */
export function usePrunedStates(callIds: readonly string[]): ReadonlyMap<string, PrunedState> {
  const store = useContext(PrunedContext)
  const snapshot = useSyncExternalStore(store.subscribe, () => {
    const { summaryIdByCall } = store.index()
    let out = ""
    for (const id of callIds) {
      const summaryId = summaryIdByCall.get(id)
      if (summaryId !== undefined) out += `${id}\u0000${summaryId}\u0000${store.isOpen(summaryId) ? 1 : 0}\u0001`
    }
    return out
  }, () => "")
  return useMemo(() => {
    const states = new Map<string, PrunedState>()
    if (!snapshot) return states
    for (const part of snapshot.split("\u0001")) {
      if (!part) continue
      const [id, summaryId, open] = part.split("\u0000")
      states.set(id, { summaryId, open: open === "1" })
    }
    return states
  }, [snapshot])
}

/** The row where a prune ran: open, it shows the summary with a jump to its calls. */
export function PrunedSummaryRow({ item }: { item: PrunedItem }) {
  const store = useContext(PrunedContext)
  const key = item.itemId
  const open = useSyncExternalStore(store.subscribe, () => store.isOpen(key), () => false)
  const indexed = useSyncExternalStore(store.subscribe, () => store.index().summaries.get(key), () => undefined)
  // The index has this summary only after its first frame
  const shown: PrunedSummaryInfo = indexed ?? {
    text: item.summary, callCount: item.callIds.length, answerCount: 0,
    freedTokens: item.freedTokens, freedChars: 0,
    keptChars: item.summary.length + item.callIds.length * STUB_CHARS,
  }
  const tokens = contextTokensLabel(shown.freedTokens, shown.freedChars, shown.keptChars)
  const label = ["Pruned context", `${shown.callCount} tool call${shown.callCount === 1 ? "" : "s"}`, tokens].filter(Boolean).join(" · ")
  return (
    <ContextRow icon={Scissors} label={label} open={open} onToggle={() => store.toggle(key)}>
      {shown.text && <LaTeXMarkdown content={shown.text} />}
      {shown.firstCall && (
        <button
          type="button"
          onClick={() => store.reveal(shown.firstCall!)}
          className="mt-1 flex items-center gap-1 rounded px-1 py-0.5 hover:text-ink"
        >
          <ArrowUp size={12} aria-hidden="true" />
          Show in {shown.answerCount} answer{shown.answerCount === 1 ? "" : "s"}
        </button>
      )}
    </ContextRow>
  )
}

export function PrunedBox({ callIds, children }: { callIds: string[]; children: ReactNode }) {
  return (
    <div className="my-1 rounded-md border border-dashed border-divider bg-surface-elevated/40 px-2 py-1" data-pruned-call={callIds.join(" ")}>
      <p className="text-[11px] text-ink-faint">pruned</p>
      {children}
    </div>
  )
}
