// Pruned context: the tool calls pi-context-prune took out of what the model sees (`~/git/pi-context-prune`, from `~/.os`).
// - Consumes its `context-prune-summary` messages: hidden in Pi, sent to the model as a user message. `details.toolCallRefs`
//   (`{shortId, toolCallId}`, older ones `toolCallIds`) lists the calls a summary replaced; the session keeps them whole
// - Provides `ThreadTranscript`'s view of the agent's context: pruned calls are hidden in their answers, the summary is one row
//   where the prune ran. Opening it shows its text and brings its calls back in place, boxed as pruned context
// - `prunedIndex` takes the transcript's turns as `Turn` ranges (`messages[start, end)`), defined here
// - Which summaries are open lives in one store (`PrunedStore`): an answer re-renders only when one of its own calls changes
"use client"

import { createContext, useContext, useMemo, useState, useSyncExternalStore, type ReactNode } from "react"
import { ArrowUp, ChevronRight, Scissors } from "lucide-react"
import { Collapse } from "@/components/ui/Collapse"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { isRecord } from "@/lib/utils"
import { formatCount } from "./contextUsage"
import { registerMessageRenderer } from "./renderers"
import type { AgentMessage, AssistantMessage, CustomMessage, ToolResultMessage } from "./types"

/** One prompt and everything up to the next: `messages[start, end)`, `start` the prompt (or a compaction). */
export interface Turn {
  start: number
  end: number
}

export const PRUNE_SUMMARY_TYPE = "context-prune-summary"

interface SummaryRef {
  shortId: string
  toolCallId: string
}

/** A pruned call: the summary that replaced it (its key) and its short ref (`t142`), empty for older summaries. */
export interface PrunedCall {
  summary: string
  shortId: string
}

export interface PrunedSummaryInfo {
  /** The summary's text without the extension's wrapper, header and footer. */
  text: string
  callCount: number
  /** The answers its calls sit in, of those still in the transcript. */
  answerCount: number
  /** Its earliest call still in the transcript, the jump target. */
  firstCall?: string
  /** Characters the model got before the prune (its calls' arguments and results) and after (the summary and the stubs left). */
  beforeChars: number
  afterChars: number
}

export interface PrunedIndex {
  calls: ReadonlyMap<string, PrunedCall>
  summaries: ReadonlyMap<string, PrunedSummaryInfo>
}

const EMPTY_INDEX: PrunedIndex = { calls: new Map(), summaries: new Map() }

/** What a pruned call still sends: `{}` for its arguments and `[pruned]` for its result. */
const STUB_CHARS = "{}[pruned]".length
const PRUNE_TOOL = "context_prune"

export function isPruneSummary(message: AgentMessage): boolean {
  return message.role === "custom" && (message as CustomMessage).customType === PRUNE_SUMMARY_TYPE
}

function refsOf(message: CustomMessage): SummaryRef[] {
  const details = isRecord(message.details) ? message.details : {}
  if (Array.isArray(details.toolCallRefs)) {
    return details.toolCallRefs.flatMap((ref): SummaryRef[] => (isRecord(ref) && typeof ref.toolCallId === "string"
      ? [{ toolCallId: ref.toolCallId, shortId: typeof ref.shortId === "string" ? ref.shortId : "" }]
      : []))
  }
  if (Array.isArray(details.toolCallIds)) return details.toolCallIds.flatMap((id): SummaryRef[] => (typeof id === "string" ? [{ toolCallId: id, shortId: "" }] : []))
  return []
}

/** A summary's key: its first call's id, unique as a call is pruned once. */
export function summaryKey(message: CustomMessage): string | undefined {
  return refsOf(message)[0]?.toolCallId
}

const HEADER = /^\s*\[pruned [^\]]*\]\s*\n?/
const FOOTER = /\n-{3,}\n\*\*Summarized tool refs\*\*[\s\S]*$/

/** The summary's own text: the extension wraps it in a tag, heads it with its range and older ones end in a refs footer. */
export function cleanSummary(text: string): string {
  return text.replace(/<\/?context-prune-summary>/g, "").trim().replace(HEADER, "").replace(FOOTER, "").trim()
}

function textContent(content: string | readonly unknown[]): string {
  if (typeof content === "string") return content
  return content.flatMap((block) => (isRecord(block) && block.type === "text" && typeof block.text === "string" ? [block.text] : [])).join("\n")
}

/** Every pruned call and every summary of `messages`, with the answers (`turns`) its calls sit in. */
export function prunedIndex(messages: readonly AgentMessage[], turns: readonly Turn[]): PrunedIndex {
  const summaries = messages.filter(isPruneSummary) as CustomMessage[]
  if (summaries.length === 0) return EMPTY_INDEX
  const calls = new Map<string, PrunedCall>()
  const refs = new Map<string, SummaryRef[]>()
  for (const message of summaries) {
    const own = refsOf(message)
    const key = own[0]?.toolCallId
    if (!key) continue
    refs.set(key, own)
    for (const ref of own) calls.set(ref.toolCallId, { summary: key, shortId: ref.shortId })
  }
  // Where each call sits (its turn, in transcript order) and what it sent. A context_prune call belongs to the summary it
  // wrote, the next one, even once a later prune covers it: the row stands in for it
  const located = new Map<string, number>()
  const sent = new Map<string, number>()
  let turn = -1
  let pruneCall: string | undefined
  messages.forEach((message, index) => {
    while (turn + 1 < turns.length && turns[turn + 1].start <= index) turn++
    if (message.role === "toolResult") {
      const result = message as ToolResultMessage
      if (calls.has(result.toolCallId)) sent.set(result.toolCallId, (sent.get(result.toolCallId) ?? 0) + textContent(result.content).length)
      return
    }
    if (isPruneSummary(message)) {
      const key = summaryKey(message as CustomMessage)
      if (pruneCall && key) calls.set(pruneCall, { summary: key, shortId: "" })
      pruneCall = undefined
      return
    }
    if (message.role !== "assistant") return
    for (const block of (message as AssistantMessage).content) {
      if (block.type !== "toolCall") continue
      if (block.name === PRUNE_TOOL) pruneCall = block.id
      if (!calls.has(block.id)) continue
      located.set(block.id, turn)
      sent.set(block.id, (sent.get(block.id) ?? 0) + JSON.stringify(block.arguments ?? {}).length)
    }
  })
  const infos = new Map<string, PrunedSummaryInfo>()
  for (const message of summaries) {
    const key = summaryKey(message)
    const own = key ? refs.get(key) : undefined
    if (!key || !own) continue
    const present = own.filter((ref) => located.has(ref.toolCallId))
    infos.set(key, {
      text: cleanSummary(textContent(message.content)),
      callCount: own.length,
      answerCount: new Set(present.map((ref) => located.get(ref.toolCallId))).size,
      firstCall: present[0]?.toolCallId,
      beforeChars: own.reduce((sum, ref) => sum + (sent.get(ref.toolCallId) ?? 0), 0),
      afterChars: textContent(message.content).length + own.length * STUB_CHARS,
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
  /** The session model's characters per token, from the context-usage measurement; 4 until it has one. */
  charsPerToken: () => number
  setCharsPerToken: (ratio: number) => void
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
  let ratio = 4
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
    charsPerToken: () => ratio,
    setCharsPerToken: (next) => {
      if (!(next > 0) || next === ratio) return
      ratio = next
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

/** The session model's characters per token, for token estimates outside the pruned rows (e.g. folds). */
export function useCharsPerToken(): number {
  const store = useContext(PrunedContext)
  return useSyncExternalStore(store.subscribe, store.charsPerToken, () => 4)
}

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
    const { calls } = store.index()
    for (const part of snapshot.split("\u0001")) {
      if (!part) continue
      const [id, summary, open] = part.split("\u0000")
      states.set(id, { summary, shortId: calls.get(id)?.shortId ?? "", open: open === "1" })
    }
    return states
  }, [snapshot, store])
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
function PrunedSummaryRow({ message }: { message: CustomMessage }) {
  const store = useContext(PrunedContext)
  const key = summaryKey(message)
  const open = useSyncExternalStore(store.subscribe, () => !!key && store.isOpen(key), () => false)
  const info = useSyncExternalStore(store.subscribe, () => (key ? store.index().summaries.get(key) : undefined), () => undefined)
  // Before the index has this summary (its first frame), read it from the message itself
  const ratio = useSyncExternalStore(store.subscribe, store.charsPerToken, () => 4)
  const [own] = useState(() => ({ text: cleanSummary(textContent(message.content)), callCount: refsOf(message).length }))
  const shown = info ?? { ...own, answerCount: 0, firstCall: undefined, beforeChars: 0, afterChars: 0 }
  const tokens = shown.beforeChars > 0
    ? `${formatCount(Math.round(shown.beforeChars / ratio))} → ${formatCount(Math.round(shown.afterChars / ratio))} tok`
    : ""
  const label = ["Pruned context", `${shown.callCount} tool call${shown.callCount === 1 ? "" : "s"}`, tokens].filter(Boolean).join(" · ")
  return (
    <div className="my-2 border-y border-dashed border-divider py-1 text-xs text-ink-muted" data-pruned-summary={key}>
      <button
        type="button"
        aria-expanded={open}
        disabled={!key}
        onClick={(event) => {
          if (!key) return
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

registerMessageRenderer(PRUNE_SUMMARY_TYPE, (message) => <PrunedSummaryRow message={message} />)
