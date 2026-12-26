// Pruned context: tool calls a harness took out of what the model sees, from the neutral `contextPruned` thread items (a harness
// with capability `contextPrune`; Pi's pi-context-prune today). No harness is named: the transcript follows the items.
// - A `contextPruned` item names the calls it replaced (`callIds`); the thread keeps them whole. Its summary text may still be
//   wrapped in pi-context-prune's tag and range header, which `cleanSummary` strips
// - Provides `ThreadTranscript`'s view of the agent's context: pruned calls are hidden in their answers, the summary is one row
//   where the prune ran (`PrunedSummaryRow`). Opening it shows its text and brings its calls back in place, boxed as pruned context
// - Token counts as `before → after`: after is what the model still gets (summary and stubs), before adds the item's
//   `freedTokens`, else 4 characters per token of the calls' arguments and results (`contextTokensLabel`, shared with folded context)
// - Which summaries are open lives in one store (`PrunedStore`): an answer re-renders only when one of its own calls changes
"use client"

import { createContext, useContext, useMemo, useSyncExternalStore, type ReactNode } from "react"
import { ArrowUp, ChevronRight, Scissors } from "lucide-react"
import { Collapse } from "@/components/ui/Collapse"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import type { ThreadItem } from "@/lib/client"
import { formatCount } from "@/lib/utils"

export type PrunedItem = Extract<ThreadItem, { kind: "contextPruned" }>

/** The estimate for counts a harness does not report, as in every harness's breakdown. */
const CHARS_PER_TOKEN = 4

/** What a pruned call still sends: `{}` for its arguments and `[pruned]` for its result. */
const STUB_CHARS = "{}[pruned]".length
/** pi-context-prune's own tool: its call belongs to the summary it wrote, the next one. */
const PRUNE_TOOL = "context_prune"

/** A pruned call: the item id of the summary that replaced it. */
export interface PrunedCall {
  summary: string
}

export interface PrunedSummaryInfo {
  /** The summary's text without the extension's wrapper, header and footer. */
  text: string
  callCount: number
  /** The answers its calls sit in, of those still in the transcript. */
  answerCount: number
  /** Its earliest call still in the transcript, the jump target. */
  firstCall?: string
  freedTokens: number | null
  freedTokensEstimated: boolean
  /** Characters the prune took out of the context: its calls' arguments and results minus the summary and the stubs left. */
  freedChars: number
  /** Characters the model still gets in their place: the summary and the stubs. */
  keptChars: number
}

export interface PrunedIndex {
  calls: ReadonlyMap<string, PrunedCall>
  summaries: ReadonlyMap<string, PrunedSummaryInfo>
}

const EMPTY_INDEX: PrunedIndex = { calls: new Map(), summaries: new Map() }

const HEADER = /^\s*\[pruned [^\]]*\]\s*\n?/
const FOOTER = /\n-{3,}\n\*\*Summarized tool refs\*\*[\s\S]*$/

/** The summary's own text: pi-context-prune wraps it in a tag, heads it with its range and older ones end in a refs footer. */
export function cleanSummary(text: string): string {
  return text.replace(/<\/?context-prune-summary>/g, "").trim().replace(HEADER, "").replace(FOOTER, "").trim()
}

/**
 * `~12k → 800 tok`: the context before and after, both estimated. After is `keptChars` at 4 characters per token; before adds
 * the freed tokens as reported, else `freedChars` at that rate. "" when nothing is known.
 */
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

/** Every pruned call and every summary of the transcript's `turns`, with the answers (turns) its calls sit in. */
export function prunedIndex(turns: readonly { items: readonly ThreadItem[] }[]): PrunedIndex {
  const summaries = turns.flatMap((turn) => turn.items.filter((item): item is PrunedItem => item.kind === "contextPruned"))
  if (summaries.length === 0) return EMPTY_INDEX
  const calls = new Map<string, PrunedCall>()
  for (const summary of summaries) for (const callId of summary.callIds) calls.set(callId, { summary: summary.itemId })

  // Where each call sits and what it sent. A context_prune call belongs to the summary it wrote, even once a later prune covers it
  const located = new Map<string, number>()
  const sent = new Map<string, number>()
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
      if (!calls.has(item.callId)) continue
      located.set(item.callId, turnIndex)
      sent.set(item.callId, toolCallChars(item))
    }
  })
  for (const [callId, summary] of pruneCallOwners) calls.set(callId, { summary })

  const infos = new Map<string, PrunedSummaryInfo>()
  for (const summary of summaries) {
    const present = summary.callIds.filter((callId) => located.has(callId))
    const sentChars = summary.callIds.reduce((sum, callId) => sum + (sent.get(callId) ?? 0), 0)
    const keptChars = summary.summary.length + summary.callIds.length * STUB_CHARS
    infos.set(summary.itemId, {
      text: cleanSummary(summary.summary),
      callCount: summary.callIds.length,
      answerCount: new Set(present.map((callId) => located.get(callId))).size,
      firstCall: present[0],
      freedTokens: summary.freedTokens,
      freedTokensEstimated: summary.freedTokensEstimated === true,
      freedChars: sentChars - keptChars,
      keptChars,
    })
  }
  return { calls, summaries: infos }
}

/** A pruned call as an answer shows it: hidden while its summary is closed, boxed while open. */
export interface PrunedState extends PrunedCall {
  open: boolean
}

export interface PrunedStore {
  subscribe: (onChange: () => void) => () => void
  index: () => PrunedIndex
  setIndex: (index: PrunedIndex) => void
  isOpen: (summary: string) => boolean
  toggle: (summary: string) => void
  /** Scrolls to a call in its answer, mounting and opening its turn; set by the transcript. */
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
    isOpen: (summary) => open.has(summary),
    toggle: (summary) => {
      const next = new Set(open)
      if (!next.delete(summary)) next.add(summary)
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
 * The pruned state of `callIds`, by call id; calls that were never pruned are absent. The snapshot is a string of only these
 * calls' states, so a prune or a toggle elsewhere leaves this answer's render alone.
 */
export function usePrunedStates(callIds: readonly string[]): ReadonlyMap<string, PrunedState> {
  const store = useContext(PrunedContext)
  const snapshot = useSyncExternalStore(store.subscribe, () => {
    const { calls } = store.index()
    let out = ""
    for (const id of callIds) {
      const call = calls.get(id)
      if (call) out += `${id}\u0000${call.summary}\u0000${store.isOpen(call.summary) ? 1 : 0}\u0001`
    }
    return out
  }, () => "")
  return useMemo(() => {
    const states = new Map<string, PrunedState>()
    if (!snapshot) return states
    for (const part of snapshot.split("\u0001")) {
      if (!part) continue
      const [id, summary, open] = part.split("\u0000")
      states.set(id, { summary, open: open === "1" })
    }
    return states
  }, [snapshot])
}

const HOLD_MS = 600

/**
 * Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by
 * frame until the layout settles; a wheel, touch or key of the reader ends it.
 */
export function holdInPlace(element: HTMLElement) {
  let root: HTMLElement | null = element.parentElement
  while (root && !/(auto|scroll)/.test(getComputedStyle(root).overflowY)) root = root.parentElement
  if (!root || typeof requestAnimationFrame === "undefined") return
  const scroller = root
  const top = element.getBoundingClientRect().top
  const end = performance.now() + HOLD_MS
  let stopped = false
  const stop = () => { stopped = true }
  const events = ["wheel", "touchstart", "keydown"] as const
  for (const name of events) scroller.addEventListener(name, stop, { passive: true, once: true })
  const step = () => {
    const shift = element.getBoundingClientRect().top - top
    if (!stopped && shift !== 0) scroller.scrollTop += shift
    if (!stopped && performance.now() < end) requestAnimationFrame(step)
    else for (const name of events) scroller.removeEventListener(name, stop)
  }
  requestAnimationFrame(step)
}

/** The row where a prune ran: one line while closed; open, its text and a jump to its calls, which reappear in place. */
export function PrunedSummaryRow({ item }: { item: PrunedItem }) {
  const store = useContext(PrunedContext)
  const key = item.itemId
  const open = useSyncExternalStore(store.subscribe, () => store.isOpen(key), () => false)
  const indexed = useSyncExternalStore(store.subscribe, () => store.index().summaries.get(key), () => undefined)
  // Before the index has this summary (its first frame), read it from the item itself
  const shown: PrunedSummaryInfo = indexed ?? {
    text: cleanSummary(item.summary), callCount: item.callIds.length, answerCount: 0,
    freedTokens: item.freedTokens, freedTokensEstimated: item.freedTokensEstimated === true, freedChars: 0,
    keptChars: item.summary.length + item.callIds.length * STUB_CHARS,
  }
  const tokens = contextTokensLabel(shown.freedTokens, shown.freedChars, shown.keptChars)
  const label = ["Pruned context", `${shown.callCount} tool call${shown.callCount === 1 ? "" : "s"}`, tokens].filter(Boolean).join(" · ")
  return (
    <div className="my-2 border-y border-dashed border-divider py-1 text-xs text-ink-muted" data-pruned-summary={key}>
      <button
        type="button"
        aria-expanded={open}
        onClick={(event) => {
          holdInPlace(event.currentTarget)
          store.toggle(key)
        }}
        className="flex items-center gap-1.5 rounded px-1 py-0.5 hover:text-ink focus-visible:outline focus-visible:outline-1"
      >
        <Scissors size={12} aria-hidden="true" />
        <ChevronRight size={12} aria-hidden="true" className={open ? "rotate-90 transition-transform" : "transition-transform"} />
        {label}
      </button>
      <Collapse open={open}>
        <div className="mt-1 pl-5">
          {shown.text && <div className="text-ink-muted"><LaTeXMarkdown content={shown.text} /></div>}
          {shown.firstCall && (
            <button
              type="button"
              onClick={() => store.reveal(shown.firstCall!)}
              className="mt-1 flex items-center gap-1 rounded px-1 py-0.5 hover:text-ink focus-visible:outline focus-visible:outline-1"
            >
              <ArrowUp size={12} aria-hidden="true" />
              Show in {shown.answerCount} answer{shown.answerCount === 1 ? "" : "s"}
            </button>
          )}
        </div>
      </Collapse>
    </div>
  )
}

/** Pruned calls brought back while their summary is open: one dashed box per run. */
export function PrunedBox({ callIds, children }: { callIds: string[]; children: ReactNode }) {
  return (
    <div className="my-1 rounded-md border border-dashed border-divider bg-surface-elevated/40 px-2 py-1" data-pruned-call={callIds.join(" ")}>
      <p className="text-[11px] text-ink-faint">pruned</p>
      {children}
    </div>
  )
}
