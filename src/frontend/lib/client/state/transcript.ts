// Turns the engine's transcript items and events into the thread state that agent views render. An item delivered again
// replaces the one shown, appended text grows it, and what did not change stays the same object, so views can memoize on it.
import { threadImageUrl, threadThumbnailUrl } from "../api"
import {
  branchSyncTitle, piCustomText, processExitOf, TERMINAL_UI_PART_TOOL, type EngineEvent, type ImageRef, type Json, type ProcessExit, type ThreadStatus,
  type NestedToolCall, type ThreadContextFold, type ToolStatusLine, type TranscriptItem, type TurnId, type UiPart, type WireContextFold,
} from "@/lib/domain/threads"
import type { EarlierItems, ThreadImage, ThreadItem, ThreadState, TimedStatusText, ToolCallPair } from "./threadTypes"

/** Names of Pi extension output that older transcripts carry as tool calls. */
const PI_EXTENSION_TOOL_PREFIXES = ["pi.custom/", "pi.entry/", "pi.widget/"]
/** What the backend adds to a message for the agent alone; the engine may join several messages into one, each with its own. */
const AGENT_NOTICES = /\s*<agent-notice>[^<]*<\/agent-notice>(?=\n\n|$)/g
/** `[label](t3-context://v1/...)`: a context reference older transcripts carry in user text. */
const CONTEXT_REFERENCE = /\[([^\]]*)\]\(t3-context:\/\/v1\/[^)]*\)/g

export function emptyThreadState(status: ThreadStatus = "idle"): ThreadState {
  return {
    transcript: { items: [], streaming: null, status, dialog: null },
    earlier: null,
    contextUsage: null,
    toolCalls: new Map(),
    itemTurns: new Map(),
    itemTimes: new Map(),
    uiParts: [],
    statusLines: {},
    engineStatusLines: new Map(),
    toolStatusLines: [],
    pending: [],
    activity: null,
  }
}

/**
 * `state` read anew, with what only events tell kept from `previous`: the activity, a running call's output and the text
 * still being written.
 */
export function withLiveProgress(state: ThreadState, threadId: string, previous: ThreadState): ThreadState {
  if (state.transcript.status !== "running") return state
  const draft = new ThreadDraft(threadId, { ...state, activity: previous.activity })
  for (const [callId, { liveOutput, startedAt }] of previous.toolCalls) {
    if (liveOutput !== undefined || startedAt !== undefined) draft.setLive(callId, { liveOutput, startedAt })
  }
  for (const item of unreadTexts(state, previous)) {
    draft.upsert(item, previous.itemTurns.get(item.itemId)!, previous.itemTimes.get(item.itemId)!)
  }
  return draft.finish()
}

/** The reasoning and answer texts of the message still being written that `state` lacks, in their order. */
function unreadTexts(state: ThreadState, previous: ThreadState): ThreadItem[] {
  const { items, streaming } = previous.transcript
  if (!streaming || state.itemTurns.has(streaming.itemId)) return []
  const turn = previous.itemTurns.get(streaming.itemId)
  const isUnreadText = (item: ThreadItem) =>
    isStreamable(item) && previous.itemTurns.get(item.itemId) === turn && !state.itemTurns.has(item.itemId)
  const firstUnread = items.findLastIndex((item) => !isUnreadText(item)) + 1
  return [...items.slice(firstUnread), streaming]
}

/** The state of a transcript just read, behind an imported thread's `history`. */
export function loadThreadState(
  threadId: string, items: TranscriptItem[], status: ThreadStatus, history: ThreadItem[] = [],
): ThreadState {
  const empty = emptyThreadState(status)
  const withHistory = { ...empty, transcript: { ...empty.transcript, items: history } }
  const draft = new ThreadDraft(threadId, withHistory)
  for (const item of items) draft.put(item)
  return draft.finish()
}

/** `state` with the older page `items` in front of its items; `earlier` is what that page still leaves out. */
export function withEarlierItems(state: ThreadState, threadId: string, items: TranscriptItem[], earlier: EarlierItems | null): ThreadState {
  const older = loadThreadState(threadId, items, "idle")
  const engineStatusLines = new Map([...older.engineStatusLines, ...state.engineStatusLines])
  const merged: ThreadState = {
    ...state,
    earlier,
    transcript: { ...state.transcript, items: [...older.transcript.items, ...state.transcript.items] },
    toolCalls: new Map([...older.toolCalls, ...state.toolCalls]),
    itemTurns: new Map([...older.itemTurns, ...state.itemTurns]),
    itemTimes: new Map([...older.itemTimes, ...state.itemTimes]),
    engineStatusLines,
  }
  // Places the UI-only parts anew: those of the older items were held back
  return new ThreadDraft(threadId, merged).finish()
}

/** `state` with the thread's UI-only parts replaced and placed among its items. */
export function withUiParts(state: ThreadState, threadId: string, parts: UiPart[]): ThreadState {
  const draft = new ThreadDraft(threadId, state)
  draft.setUiParts(parts)
  return draft.finish()
}

/** `state` with the thread's tool-server status lines replaced and merged into `statusLines`. */
export function withToolStatusLines(state: ThreadState, threadId: string, lines: ToolStatusLine[]): ThreadState {
  const draft = new ThreadDraft(threadId, state)
  draft.setToolStatusLines(lines)
  return draft.finish()
}

/** `state` after `events`, in order. Returns `state` itself when `events` is empty. */
export function applyThreadEvents(state: ThreadState, threadId: string, events: readonly EngineEvent[]): ThreadState {
  if (events.length === 0) return state
  const draft = new ThreadDraft(threadId, state)
  for (const event of events) draft.apply(event)
  return draft.finish()
}

function isJsonObject(value: Json | undefined): value is { [key: string]: Json } {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

/** The message of a harness's own error item (a provider refusal such as an exhausted plan), none for other items. */
function nativeErrorMessage(item: Extract<TranscriptItem, { type: "native" }>): string | undefined {
  if (item.kind !== "error" || !isJsonObject(item.data)) return undefined
  // Newer items keep a provider failure under `failure.message`; older items carry `message` directly.
  const failure = item.data.failure
  const message = isJsonObject(failure) ? failure.message : item.data.message
  return typeof message === "string" && message.trim() !== "" ? message : undefined
}

/** The factory's message to the agent about commits merged into its worktree. */
const BRANCH_SYNC_KIND = "custom/factory-sync"

/** That message as injected context: its diffs are for the agent, the user gets one line, on the phone too. Undefined for other items. */
function branchSyncItem(item: Extract<TranscriptItem, { type: "native" }>): ThreadItem | undefined {
  if (item.kind !== BRANCH_SYNC_KIND || !isJsonObject(item.data)) return undefined
  const text = piCustomText(item.data.content).trim()
  if (!text) return undefined
  return { kind: "contextInjected", itemId: item.id, text, summary: branchSyncTitle(text), outcome: "info", source: { kind: "consumer", name: "factory" } }
}

/** `custom/<customType>`, `entry/<customType>` or `widget/<widgetKey>` for a Pi extension tool name, else null. */
function piExtensionType(toolName: string): string | null {
  const prefix = PI_EXTENSION_TOOL_PREFIXES.find((candidate) => toolName.startsWith(candidate))
  return prefix ? toolName.slice("pi.".length) : null
}

/** The extension tool's input merged with its parsed output; output that is no JSON object becomes `content`. */
function piExtensionPayload(input: Json, output: string | undefined): Json {
  const inputFields = isJsonObject(input) ? input : {}
  if (output === undefined) return inputFields
  let parsed: Json
  try {
    parsed = JSON.parse(output) as Json
  } catch {
    parsed = output
  }
  return { ...inputFields, ...(isJsonObject(parsed) ? parsed : { content: parsed }) }
}

/** A wire fold and the folds it covers, of all depths, in the shape the views read. */
function contextFoldOf({ from, to, summary, freedTokens, title, ledger, children }: WireContextFold): ThreadContextFold {
  return { fromItemId: from, toItemId: to, summary, freedTokens, title, ledger, children: children?.map(contextFoldOf) }
}

function toolCallItem(
  threadId: string, callId: string, { call, result, liveOutput, startedAt }: ToolCallPair & { call: NonNullable<ToolCallPair["call"]> }, nestedCalls: NestedToolCall[],
): ThreadItem {
  const extensionType = piExtensionType(call.name)
  if (extensionType !== null) {
    return { kind: "harness", itemId: call.id, harness: "pi", type: extensionType, payload: piExtensionPayload(call.input, result?.output) }
  }
  const toolResult = result && {
    content: result.output, isError: result.isError, images: result.images,
    ...(result.outputChars !== undefined && { shortened: { threadId, callId, chars: result.outputChars } }),
    ...(result.diff !== undefined && { diff: result.diff }), ...(result.card !== undefined && { card: result.card }),
    ...(result.durationMs !== undefined && { durationMs: result.durationMs }),
  }
  return {
    kind: "toolCall", itemId: call.id, callId, toolName: call.name, args: call.input, calledAt: call.at,
    ...(toolResult ? { result: toolResult } : { ...(liveOutput !== undefined && { liveOutput }), ...(startedAt !== undefined && { startedAt }) }),
    ...(nestedCalls.length > 0 && { nestedCalls }),
  }
}

/** Each part's last item, so placing the parts anew keeps their items' identity. */
const uiPartItems = new WeakMap<UiPart, ThreadItem>()

function uiPartItem(part: UiPart, index: number): ThreadItem {
  const itemId = `ui-part:${index}`
  const knownItem = uiPartItems.get(part)
  if (knownItem?.itemId === itemId) return knownItem
  const item: ThreadItem = { kind: "uiPart", itemId, callId: part.callId, tool: part.tool, at: part.at, content: part.content }
  uiPartItems.set(part, item)
  return item
}

function haveSameItems(first: ThreadItem[], second: ThreadItem[]): boolean {
  return first.length === second.length && first.every((item, index) => item === second[index])
}

function isEarlier(time: string, than: string): boolean {
  return Date.parse(time) < Date.parse(than)
}

/**
 * `items` with `parts` (oldest first) placed by time, without process exits, which their own item shows, and without parts
 * from before `loadedFrom`, whose items are not loaded yet.
 */
function placeUiParts(
  items: ThreadItem[], parts: UiPart[], itemTimes: ReadonlyMap<string, string>, loadedFrom: string | null,
): ThreadItem[] {
  if (parts.length === 0) return items
  const timedParts: { at: string; item: ThreadItem }[] = []
  // The index is the item's id: leave parts out here, not before, so the others keep theirs
  parts.forEach((part, index) => {
    if (processExitPartOf(part) !== null) return
    if (loadedFrom !== null && isEarlier(part.at, loadedFrom)) return
    timedParts.push({ at: part.at, item: uiPartItem(part, index) })
  })

  const placed: ThreadItem[] = []
  let nextTimedPart = 0
  const isNextPartEarlierThan = (itemTime: string | undefined) =>
    itemTime !== undefined && nextTimedPart < timedParts.length && isEarlier(timedParts[nextTimedPart].at, itemTime)
  for (const item of items) {
    while (isNextPartEarlierThan(itemTimes.get(item.itemId))) placed.push(timedParts[nextTimedPart++].item)
    placed.push(item)
  }
  placed.push(...timedParts.slice(nextTimedPart).map(({ item }) => item))
  return placed
}

/** The `processExit` content of an ended background process's part; null for every other part. */
function processExitPartOf(part: UiPart): ProcessExit | null {
  return part.tool === TERMINAL_UI_PART_TOOL ? processExitOf(part.content) : null
}

/** A `terminal` part that is no `processExit`: an earlier genai-host's exit record, never shown. */
function isLegacyTerminalPart(part: UiPart): boolean {
  return part.tool === TERMINAL_UI_PART_TOOL && processExitOf(part.content) === null
}

interface TimedProcessExit {
  at: string
  processExit: ProcessExit
}

function isSameProcessExit(first: ProcessExit | undefined, second: ProcessExit | undefined): boolean {
  return first?.process === second?.process && first?.exit === second?.exit && first?.output === second?.output
}

/** `items` with each process's `contextInjected` item carrying its exit: the latest of `exits` (oldest first) not later than the item. */
function pairProcessExits(items: ThreadItem[], exits: TimedProcessExit[], itemTimes: ReadonlyMap<string, string>): ThreadItem[] {
  const untaken = [...exits]
  return items.map((item) => {
    if (item.kind !== "contextInjected" || item.source.kind !== "process") return item
    const processName = item.source.name
    const itemTime = itemTimes.get(item.itemId)
    const isCandidate = ({ at, processExit }: TimedProcessExit) =>
      processExit.process === processName && itemTime !== undefined && !isEarlier(itemTime, at)
    const takenIndex = untaken.findLastIndex(isCandidate)
    const processExit = takenIndex < 0 ? undefined : untaken.splice(takenIndex, 1)[0].processExit
    if (isSameProcessExit(item.processExit, processExit)) return item
    const paired = { ...item, processExit }
    if (processExit === undefined) delete paired.processExit
    return paired
  })
}

/** Key -> text of the lines set now; on a key set by the engine and a tool server, the later `at` wins. */
function mergeStatusLines(engineLines: ReadonlyMap<string, TimedStatusText>, toolLines: ToolStatusLine[]): Record<string, string> {
  const latest = new Map(engineLines)
  for (const line of toolLines) {
    const current = latest.get(line.key)
    if (current === undefined || !isEarlier(line.at, current.at)) latest.set(line.key, line)
  }
  return Object.fromEntries([...latest].flatMap(([key, { text }]) => text === null ? [] : [[key, text]]))
}

function isStreamable(item: ThreadItem): item is Extract<ThreadItem, { kind: "assistant" | "reasoning" }> {
  return item.kind === "assistant" || item.kind === "reasoning"
}

/** One mutable copy of a state, so a batch of events copies the item list once. */
class ThreadDraft {
  private readonly previousItems: ThreadItem[]
  private readonly items: ThreadItem[]
  private streaming: ThreadItem | null
  private status: ThreadStatus
  private dialog: ThreadState["transcript"]["dialog"]
  private contextUsage: ThreadState["contextUsage"]
  private readonly toolCalls: Map<string, ToolCallPair>
  private readonly itemTurns: Map<string, TurnId>
  private readonly itemTimes: Map<string, string>
  private uiParts: UiPart[]
  private statusLines: Record<string, string>
  private readonly engineStatusLines: Map<string, TimedStatusText>
  private toolStatusLines: ToolStatusLine[]
  /** An engine or tool-server line changed: `statusLines` is merged anew in `finish`. */
  private haveStatusLinesChanged = false
  private pending: ThreadState["pending"]
  private activity: ThreadState["activity"]

  private readonly earlier: EarlierItems | null
  /** The time of the first loaded item while older ones are left out, null once the transcript is whole. */
  private readonly loadedFrom: string | null

  constructor(private readonly threadId: string, state: ThreadState) {
    this.earlier = state.earlier
    const firstTime = state.transcript.items.map(({ itemId }) => state.itemTimes.get(itemId)).find((time) => time !== undefined)
    this.loadedFrom = state.earlier === null ? null : firstTime ?? null
    this.previousItems = state.transcript.items
    // UI-only parts are placed again in `finish`, so the draft works on the engine's items only
    this.items = state.transcript.items.filter((item) => item.kind !== "uiPart")
    this.streaming = state.transcript.streaming
    this.status = state.transcript.status
    this.dialog = state.transcript.dialog
    this.contextUsage = state.contextUsage
    this.toolCalls = new Map(state.toolCalls)
    this.itemTurns = new Map(state.itemTurns)
    this.itemTimes = new Map(state.itemTimes)
    this.uiParts = state.uiParts
    this.statusLines = state.statusLines
    this.engineStatusLines = new Map(state.engineStatusLines)
    this.toolStatusLines = state.toolStatusLines
    this.pending = state.pending
    this.activity = state.activity
  }

  apply(event: EngineEvent): void {
    switch (event.type) {
      case "item.added":
      case "item.updated":
        return this.put(event.item)
      case "item.appended":
        return this.appendText(event.itemId, event.offset, event.text)
      case "turn.started":
        return this.setStatus("running")
      case "turn.ended":
        this.dialog = null
        this.activity = null
        if (event.result.status === "failed" && !this.hasErrorNotice(event.turn)) {
          this.upsert({ kind: "notice", itemId: `turn-failed:${event.turn}`, level: "error", text: event.result.message }, event.turn, event.at)
        }
        return this.setStatus(event.result.status === "failed" ? "failed" : "idle")
      case "session.updated":
        return this.setStatus(this.dialog ? "waiting" : event.summary.status)
      case "context.usage":
        this.contextUsage = event.usage
        return
      case "dialog.requested":
        this.dialog = { type: "extension", request: event.request }
        return this.setStatus("waiting")
      case "dialog.ended": {
        const isOpenDialog = this.dialog?.request.requestId === event.requestId
        if (!isOpenDialog) return
        this.dialog = null
        return this.setStatus("running")
      }
      case "pending.updated":
        this.pending = event.pending
        return
      case "activity":
        this.activity = event.activity
        // An older engine service sends no `startedAt`
        this.setStartTimes((event.activity?.kind === "tools" && event.activity.startedAt) || {})
        return
      case "tool.output":
        return this.setLive(event.callId, { liveOutput: event.output ?? undefined })
    }
  }

  put(item: TranscriptItem): void {
    switch (item.type) {
      case "tool_call": {
        const { parentCallId } = item
        const call = { id: item.id, name: item.name, input: item.input, turn: item.turn, at: item.at, ...(parentCallId !== undefined && { parentCallId }) }
        this.toolCalls.set(item.callId, { ...this.toolCalls.get(item.callId), call })
        if (parentCallId !== undefined) this.addNestedCall(parentCallId, item.callId)
        return this.showToolCall(item.callId)
      }
      case "tool_result": {
        const images = (item.images ?? []).map((image) => this.image(image))
        const result = { output: item.output, outputChars: item.outputChars, isError: item.isError, images, diff: item.diff, card: item.card, durationMs: item.durationMs }
        this.toolCalls.set(item.callId, { ...this.toolCalls.get(item.callId), result })
        return this.showToolCall(item.callId)
      }
      case "status":
        this.engineStatusLines.set(item.key, { text: item.text, at: item.at })
        this.haveStatusLinesChanged = true
        return
      case "notice":
        return
      default: {
        const mapped = this.map(item)
        if (mapped !== null) this.upsert(mapped, item.turn, item.at)
      }
    }
  }

  /** Put `appended` at `offset` of a known item's text; an unknown item or a gap waits for the next whole item. */
  private appendText(itemId: string, offset: number, appended: string): void {
    const isStreamingItem = this.streaming?.itemId === itemId
    const index = isStreamingItem ? -1 : this.items.findLastIndex((existing) => existing.itemId === itemId)
    const item = isStreamingItem ? this.streaming : this.items[index]
    if (!item || !isStreamable(item) || offset > item.text.length) return
    const text = item.text.slice(0, offset) + appended
    if (text === item.text) return
    if (isStreamingItem) this.streaming = { ...item, text }
    else this.items[index] = { ...item, text }
  }

  setLive(callId: string, live: Pick<ToolCallPair, "liveOutput" | "startedAt">): void {
    this.toolCalls.set(callId, { ...this.toolCalls.get(callId), ...live })
    this.showToolCall(callId)
  }

  /** `startedAt`: the calls running now. One that left them ended, though its result may come only with its siblings'. */
  private setStartTimes(startedAt: Record<string, string>): void {
    for (const [callId, pair] of this.toolCalls) {
      if (pair.startedAt !== undefined && startedAt[callId] === undefined) this.setLive(callId, { startedAt: undefined })
    }
    for (const [callId, at] of Object.entries(startedAt)) {
      if (this.toolCalls.get(callId)?.startedAt !== at) this.setLive(callId, { startedAt: at })
    }
  }

  setUiParts(parts: UiPart[]): void {
    this.uiParts = parts.filter((part) => !isLegacyTerminalPart(part))
  }

  setToolStatusLines(lines: ToolStatusLine[]): void {
    this.toolStatusLines = lines
    this.haveStatusLinesChanged = true
  }

  finish(): ThreadState {
    const exits = this.uiParts.flatMap((part) => {
      const processExit = processExitPartOf(part)
      return processExit ? [{ at: part.at, processExit }] : []
    })
    const pairedItems = pairProcessExits(this.items, exits, this.itemTimes)
    const placedItems = placeUiParts(pairedItems, this.uiParts, this.itemTimes, this.loadedFrom)
    const items = haveSameItems(placedItems, this.previousItems) ? this.previousItems : placedItems
    return {
      earlier: this.earlier,
      transcript: { items, streaming: this.streaming, status: this.status, dialog: this.dialog },
      contextUsage: this.contextUsage,
      toolCalls: this.toolCalls,
      itemTurns: this.itemTurns,
      itemTimes: this.itemTimes,
      uiParts: this.uiParts,
      statusLines: this.haveStatusLinesChanged ? mergeStatusLines(this.engineStatusLines, this.toolStatusLines) : this.statusLines,
      engineStatusLines: this.engineStatusLines,
      toolStatusLines: this.toolStatusLines,
      pending: this.pending,
      activity: this.activity,
    }
  }

  /** The item's ThreadItem; null for a type this copy does not know. */
  private map(item: Exclude<TranscriptItem, { type: "tool_call" | "tool_result" | "status" | "notice" }>): ThreadItem | null {
    switch (item.type) {
      case "user": {
        const contextLabels: string[] = []
        const text = item.content
          .flatMap((part) => part.type === "text" ? [part.text] : [])
          .join("\n")
          .replace(CONTEXT_REFERENCE, (_reference, label: string) => {
            contextLabels.push(label)
            return ""
          })
          .trim()
        const images = item.content.flatMap((part) => part.type === "image" ? [this.image(part.image)] : [])
        return { kind: "user", itemId: item.id, text: text.replace(AGENT_NOTICES, ""), images, contextLabels }
      }
      case "assistant":
      case "reasoning":
        return { kind: item.type, itemId: item.id, text: item.text }
      case "native": {
        const message = nativeErrorMessage(item)
        if (message !== undefined) return { kind: "notice", itemId: item.id, level: "error", text: message }
        const branchSync = branchSyncItem(item)
        if (branchSync !== undefined) return branchSync
        return { kind: "harness", itemId: item.id, harness: item.harness, type: item.kind, payload: item.data }
      }
      case "context_folded":
        return { kind: "contextFolded", itemId: item.id, ...contextFoldOf(item) }
      case "context_pruned":
        return { kind: "contextPruned", itemId: item.id, callIds: item.callIds, summary: item.summary, freedTokens: item.freedTokens }
      case "context_injected":
        return { kind: "contextInjected", itemId: item.id, text: item.text, summary: item.summary, outcome: item.outcome, source: item.source }
      default:
        return null
    }
  }

  /** Record `callId` among the calls `parentCallId`'s tool made, once, in arrival order. */
  private addNestedCall(parentCallId: string, callId: string): void {
    const parent = this.toolCalls.get(parentCallId)
    const nestedCallIds = parent?.nestedCallIds ?? []
    if (nestedCallIds.includes(callId)) return
    this.toolCalls.set(parentCallId, { ...parent, nestedCallIds: [...nestedCallIds, callId] })
  }

  /** The agent's own call `callId` descends from (itself for one), undefined while a call on the way up is unknown. */
  private ownCallOf(callId: string): string | undefined {
    let current = callId
    for (;;) {
      const call = this.toolCalls.get(current)?.call
      if (call === undefined) return undefined
      if (call.parentCallId === undefined) return current
      current = call.parentCallId
    }
  }

  /** Show the `toolCall` item of the agent's own call `callId` belongs to, with its result and nested calls, once that call is known. */
  private showToolCall(callId: string): void {
    const ownCallId = this.ownCallOf(callId)
    if (ownCallId === undefined) return
    const pair = this.toolCalls.get(ownCallId)!
    const call = pair.call!
    this.upsert(toolCallItem(this.threadId, ownCallId, { ...pair, call }, this.nestedCallsOf(ownCallId)), call.turn, call.at)
  }

  /** The calls `callId`'s tool made, each followed by the calls it made in turn. */
  private nestedCallsOf(callId: string): NestedToolCall[] {
    const nestedCallIds = this.toolCalls.get(callId)?.nestedCallIds ?? []
    return nestedCallIds.flatMap((nestedCallId) => {
      // Listed only once its call arrived (`addNestedCall`)
      const { call, result } = this.toolCalls.get(nestedCallId)!
      const nestedCall: NestedToolCall = {
        callId: nestedCallId, parentCallId: callId, toolName: call!.name, args: call!.input,
        ...(result && { result: { content: result.output, isError: result.isError } }),
      }
      return [nestedCall, ...this.nestedCallsOf(nestedCallId)]
    })
  }

  /** Whether `turn` already shows an error of its own, so the turn's generic failure line adds nothing. */
  private hasErrorNotice(turn: TurnId): boolean {
    return this.items.some((item) => item.kind === "notice" && item.level === "error" && this.itemTurns.get(item.itemId) === turn)
  }

  private image(image: ImageRef): ThreadImage {
    const url = threadImageUrl(this.threadId, image)
    return { url, thumbUrl: threadThumbnailUrl(url), mimeType: image.mimeType }
  }

  /** Replace the item with the same id where it is, else add it after every other. */
  upsert(mappedItem: ThreadItem, turn: TurnId, at: string): void {
    // Every item but an imported history's has its turn kept, so only a re-delivered one is searched for
    const isKnown = this.itemTurns.has(mappedItem.itemId)
    // A change of an item in a page not loaded yet: that page brings it
    if (!isKnown && this.loadedFrom !== null && isEarlier(at, this.loadedFrom)) return
    this.itemTurns.set(mappedItem.itemId, turn)
    this.itemTimes.set(mappedItem.itemId, at)
    const item = { ...mappedItem, turnId: turn }
    const index = isKnown ? this.items.findLastIndex((existing) => existing.itemId === item.itemId) : -1
    if (index >= 0) {
      this.items[index] = item
      return
    }
    if (this.streaming?.itemId === item.itemId) {
      this.streaming = item
      return
    }
    this.commitStreaming()
    if (isStreamable(item) && this.status === "running") this.streaming = item
    else this.items.push(item)
  }

  private commitStreaming(): void {
    if (!this.streaming) return
    this.items.push(this.streaming)
    this.streaming = null
  }

  private setStatus(status: ThreadStatus): void {
    if (status !== "running") this.commitStreaming()
    this.status = status
  }
}
