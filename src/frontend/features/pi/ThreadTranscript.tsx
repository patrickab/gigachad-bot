// The one rendering of a thread's items (contract thread-view): turn cards, tool rows and the Pi item renderers. Used by
// `ThreadView` (a live thread) and the factory's `TaskSession` (a read-only legacy session file).
// - Turns start at each user item; reasoning and tool calls (`read` aside) fold into "Process details", the live turn's last run stays open
// - Harness items render through the item renderer registry (`features/threads/renderers.ts`); an unregistered Pi `custom/*` item shows
//   its text when displayed, every other unregistered one nothing (widgets feed the roster)
// - UI-only parts render through their tool's renderer (`renderUiPart`); an unregistered one shows its content as text
// - Importing this module registers the Pi item renderers (factory, btw, brainstorm diff, pruned context, subagents, video),
//   the `factory` and memory tool rows, the `shell` part of a `!`/`!!` run and the row of a `/files` open (`openFile.tsx`)
// - Folded context (`FoldedContext.tsx`): a closed fold hides its turns and stands in for them as one row before the next shown
//   turn; a search revealing a hidden turn opens the folds over it. A fold naming no turns shows its row where its item sits
// - Pruned context (`PrunedContext.tsx`): calls a prune summary covers, and the reasoning of their Pi
//   message, hide while the summary is closed and show boxed while open; "Show in N answers" jumps to the first call
// - Factory events render inside the tab's factory view: Alt+V switches cards and agent text (`interactive` views only, not a
//   read-only session file), a decision jumps to its notice
// - Jumps (a pruned call, a factory notice) open the folds over their turn and hold until the search reveals another hit
// - Turn actions (`turnActions`) show on settled turns only: fork needs the checkpoint of the turn's last item, edit a prompt
// - `reveal`, `scrollRef` and `header` pass to the column unchanged, for a search's jump, highlights and hit bar
"use client"

import "@gigachad/chat-ui/turn.css"
import { createContext, Fragment, memo, useCallback, useContext, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { useTabActive, useTabId } from "@/contexts/TabContext"
import { Brain, ChevronRight, Loader2 } from "lucide-react"
import { PREVIEW_HEAD_CHARS, previewHead, TurnPreview, TurnSurface } from "@gigachad/chat-ui"
import { LaTeXMarkdown, type FileLinks } from "@/components/content/LaTeXMarkdown"
import { Collapse } from "@/components/ui/Collapse"
import { MessageAttachments } from "@/features/chat/messages/MessageAttachments"
import { AttachmentPreview } from "@/features/chat/preview/AttachmentPreview"
import { ConversationColumn, type ConversationColumnProps, type ConversationReveal, type ConversationTurn } from "@/features/conversation/ConversationColumn"
import { TurnAnswer, TurnQuestion } from "@/features/conversation/TurnQuestion"
import { ProcessDetails, ProcessSummary } from "@/features/conversation/tools/ProcessDetails"
import { ToolCallRow } from "@/features/conversation/tools/ToolCallRow"
import { renderToolCall } from "@/features/conversation/tools/renderers"
import { renderHarnessItem, renderUiPart, type HarnessItem, type UiPartItem } from "@/features/threads/renderers"
import type { CheckpointId, ThreadImage, ThreadItem, Transcript } from "@/lib/client"
import "./BrainstormDiffNotice"
import { factoryRulings } from "./factoryCard"
import "./FactoryNotices"
import "./FactoryTool"
import { createNoticeKeys, FactoryViewProvider, useTabAgentText, type FactoryView } from "./factoryView"
import { FOLD_TYPE, FoldRow, foldRows, foldsCovering, hiddenTurns, threadFoldIndex, type FoldContent } from "./FoldedContext"
import "./MemoryTool"
import { OpenFileContext } from "./openFile"
import { createPrunedStore, PRUNE_SUMMARY_TYPE, PrunedBox, PrunedProvider, prunedIndex, usePrunedStates, type PrunedState, type PrunedStore, type Turn } from "./PrunedContext"
import "./ShellOutput"
import "./SubagentMessages"
import "./VideoPreview"
import { isSilentShellNotice } from "./ShellNotices"
import { piCustomText } from "@/lib/domain/threads"
import type { Attachment } from "@/lib/domain/types"
import { resolveLocalFileHref } from "@/lib/fileLinks"
import { isRecord } from "@/lib/utils"
import type { AgentMessage, AssistantMessage, CustomMessage, ToolCall, ToolResultMessage, ToolRun } from "./types"

/** The transcript this component draws, for features that may import `features/pi` but not `features/threads` (the factory). */
export type { Transcript }

export type UserItem = Extract<ThreadItem, { kind: "user" }>
type ToolCallItem = Extract<ThreadItem, { kind: "toolCall" }>

const MAX_LABEL_LENGTH = 80
/** Calls of these tools are always visible between the texts, never folded (a `read` shows what the agent looked at). */
const ALWAYS_VISIBLE_TOOLS = new Set(["read"])

/** What a settled turn offers besides reading it; an absent action shows no button. */
export interface ThreadTurnActions {
  /** Branch a new thread off the checkpoint captured when the turn ended. */
  onFork?: (checkpointId: CheckpointId) => void
  /** Replace the turn's `prompt` by `text`, dropping the turn and every later one. */
  onEdit?: (prompt: UserItem, text: string) => void
}

/** Where a search points the column: the hit's turn to reveal, the scroll root its highlights paint in and its bar above the turns. */
export type ThreadTranscriptSearch = Pick<ConversationColumnProps<ConversationTurn>, "reveal" | "scrollRef" | "header">

/** One turn: the user item that opened it (none for items before the first prompt) and every item after it. */
interface ThreadTurn extends ConversationTurn {
  prompt: UserItem | null
  items: ThreadItem[]
}

function clip(text: string): string {
  const firstLine = text.trim().split("\n")[0] ?? ""
  return firstLine.length <= MAX_LABEL_LENGTH ? firstLine : `${firstLine.slice(0, MAX_LABEL_LENGTH)}\u2026`
}

function turnsOf(items: ThreadItem[]): Omit<ThreadTurn, "live">[] {
  const turns: Omit<ThreadTurn, "live">[] = []
  for (const item of items) {
    if (item.kind === "user") {
      turns.push({ key: item.itemId, label: clip(item.text) || "(empty)", prompt: item, items: [] })
      continue
    }
    if (turns.length === 0) turns.push({ key: `before-${item.itemId}`, label: "", prompt: null, items: [] })
    turns.at(-1)!.items.push(item)
  }
  return turns
}

function isActivity(item: ThreadItem): boolean {
  return item.kind === "reasoning" || (item.kind === "toolCall" && !ALWAYS_VISIBLE_TOOLS.has(item.toolName))
}

function imageAttachments(images: ThreadImage[], name: string): Attachment[] {
  return images.map((image, index) => ({ name: `${name}-${index + 1}`, mime: image.mimeType, url: image.url, active: true }))
}

/** A thread's tool call as the tool rows read it: Pi's call and run shapes. */
function toolCallOf(item: ToolCallItem): ToolCall {
  return { type: "toolCall", id: item.callId, name: item.toolName, arguments: isRecord(item.args) ? item.args : {} }
}

function toolRunOf(item: ToolCallItem, isTurnRunning: boolean): ToolRun | undefined {
  if (!item.result) return isTurnRunning ? { isError: false, running: true } : undefined
  return { result: { content: [{ type: "text", text: item.result.content }] }, isError: item.result.isError, running: false }
}

/** A background session that ended well stays out of the transcript, as in the Pi tab. */
function isSilentShellItem(item: HarnessItem): boolean {
  if (item.type !== "custom/interactive-shell-transfer" || !isRecord(item.payload)) return false
  return isSilentShellNotice({ role: "custom", customType: "interactive-shell-transfer", details: item.payload.details } as AgentMessage)
}

/** A harness item no renderer took: a displayed Pi `custom/*` message's text, nothing else. */
function unrenderedHarnessItem(item: HarnessItem, fileLinks: FileLinks): ReactNode {
  if (!item.type.startsWith("custom/") || !isRecord(item.payload) || item.payload.display === false) return null
  const text = piCustomText(item.payload.content)
  return text ? <LaTeXMarkdown content={text} fileLinks={fileLinks} /> : null
}

/** A UI-only part no renderer took: its content as text. */
function unrenderedUiPart(part: UiPartItem): ReactNode {
  const text = typeof part.content === "string" ? part.content : JSON.stringify(part.content, null, 2)
  return <pre className="my-1 max-h-64 overflow-auto whitespace-pre-wrap font-mono text-xs text-ink-subtle">{text}</pre>
}

/** The `customType` of a Pi `custom/*` harness item, undefined for every other item. */
function piCustomType(item: ThreadItem): string | undefined {
  const isPiCustom = item.kind === "harness" && item.harness === "pi" && item.type.startsWith("custom/")
  return isPiCustom ? item.type.slice("custom/".length) : undefined
}

function payloadDetails(item: ThreadItem): unknown {
  return item.kind === "harness" && isRecord(item.payload) ? item.payload.details : undefined
}

function isFactoryNotice(item: ThreadItem, noticeKey: string): boolean {
  const details = payloadDetails(item)
  return piCustomType(item) === "factory-notice" && isRecord(details) && details.key === noticeKey
}

/** The Pi messages of `item` that pruned context reads: a tool call with its result, a prune summary. */
function prunedContextMessagesOf(item: ThreadItem): AgentMessage[] {
  if (item.kind === "toolCall") {
    const call: AssistantMessage = { role: "assistant", content: [toolCallOf(item)], provider: "", model: "", stopReason: "toolUse", timestamp: 0 }
    if (!item.result) return [call]
    const result: ToolResultMessage = {
      role: "toolResult", toolCallId: item.callId, toolName: item.toolName, content: [{ type: "text", text: item.result.content }], isError: item.result.isError, timestamp: 0,
    }
    return [call, result]
  }
  if (piCustomType(item) !== PRUNE_SUMMARY_TYPE || item.kind !== "harness" || !isRecord(item.payload)) return []
  const { content, details } = item.payload
  const summaryContent = typeof content === "string" || Array.isArray(content) ? content as CustomMessage["content"] : ""
  return [{ role: "custom", customType: PRUNE_SUMMARY_TYPE, content: summaryContent, display: false, details, timestamp: 0 }]
}

/** The pruned calls and summaries of `turns`, read through Pi's messages so the Pi tab's index applies unchanged. */
function threadPrunedIndex(turns: readonly Omit<ThreadTurn, "live">[]) {
  const messages: AgentMessage[] = []
  const ranges: Turn[] = []
  for (const turn of turns) {
    const start = messages.length
    for (const item of turn.items) messages.push(...prunedContextMessagesOf(item))
    ranges.push({ start, end: messages.length })
  }
  return prunedIndex(messages, ranges)
}

/** A pruned item's state by its item id: a pruned call (with its call id) and the reasoning of its Pi message. */
type PrunedItems = ReadonlyMap<string, PrunedState & { callId?: string }>

const NO_PRUNED_ITEMS: PrunedItems = new Map()

/**
 * Each item's Pi assistant message, by the id of the item that starts it. Thread items carry no message id: a message is
 * read as its reasoning and text, then its tool calls, so reasoning or text after anything else starts the next one.
 */
function assistantMessageKeys(items: readonly ThreadItem[]): Map<string, string> {
  const keys = new Map<string, string>()
  let messageKey: string | undefined
  let previous: ThreadItem | undefined
  for (const item of items) {
    const isMessageText = item.kind === "reasoning" || item.kind === "assistant"
    const followsMessageText = previous?.kind === "reasoning" || previous?.kind === "assistant"
    if (messageKey === undefined || (isMessageText && !followsMessageText)) messageKey = item.itemId
    keys.set(item.itemId, messageKey)
    previous = item
  }
  return keys
}

/**
 * The agent's view of `items`, as the Pi tab shows it: a pruned call and the reasoning of its message are left out while their
 * summary is closed; open, they stay and `pruned` names them, so they render boxed.
 */
function usePrunedItems(items: ThreadItem[]): { items: ThreadItem[]; pruned: PrunedItems } {
  const callIds = items.flatMap((item) => (item.kind === "toolCall" ? [item.callId] : []))
  const states = usePrunedStates(callIds)
  if (states.size === 0) return { items, pruned: NO_PRUNED_ITEMS }
  const messageKeys = assistantMessageKeys(items)
  const pruned = new Map<string, PrunedState & { callId?: string }>()
  const stateByMessage = new Map<string, PrunedState>()
  for (const item of items) {
    const state = item.kind === "toolCall" ? states.get(item.callId) : undefined
    if (!state || item.kind !== "toolCall") continue
    pruned.set(item.itemId, { ...state, callId: item.callId })
    const messageKey = messageKeys.get(item.itemId)!
    if (!stateByMessage.has(messageKey)) stateByMessage.set(messageKey, state)
  }
  for (const item of items) {
    const state = item.kind === "reasoning" ? stateByMessage.get(messageKeys.get(item.itemId)!) : undefined
    if (state) pruned.set(item.itemId, state)
  }
  return { items: items.filter((item) => pruned.get(item.itemId)?.open !== false), pruned }
}

/** `items` rendered in order, each run of pruned items of one summary in a dashed box. */
function renderBoxed(items: ThreadItem[], pruned: PrunedItems, render: (item: ThreadItem) => ReactNode): ReactNode[] {
  const rendered: ReactNode[] = []
  let run: ThreadItem[] = []
  const closeRun = () => {
    if (run.length === 0) return
    const callIds = run.flatMap((item) => pruned.get(item.itemId)?.callId ?? [])
    rendered.push(<PrunedBox key={`pruned-${run[0].itemId}`} callIds={callIds}>{run.map(render)}</PrunedBox>)
    run = []
  }
  for (const item of items) {
    const state = pruned.get(item.itemId)
    const isSameSummary = run.length > 0 && pruned.get(run[0].itemId)!.summary === state?.summary
    if (!isSameSummary) closeRun()
    if (state) run.push(item)
    else rendered.push(render(item))
  }
  closeRun()
  return rendered
}

const PreviewContext = createContext<(attachment: Attachment) => void>(() => {})

/** The folds that name no turns, by their item's id, and which folds are open. */
interface UnplacedFolds {
  folds: ReadonlyMap<string, FoldContent[]>
  open: ReadonlySet<string>
  toggle: (id: string) => void
}

const UnplacedFoldsContext = createContext<UnplacedFolds>({ folds: new Map(), open: new Set(), toggle: () => {} })

/** The rows of the folds a fold item holds that name no turns: shown where the item sits, hiding nothing. */
function UnplacedFoldRows({ itemId }: { itemId: string }) {
  const { folds, open, toggle } = useContext(UnplacedFoldsContext)
  return folds.get(itemId)?.map((fold) => <FoldRow key={fold.id} fold={fold} open={open.has(fold.id)} onToggle={toggle} />) ?? null
}

function ItemImages({ attachments }: { attachments: Attachment[] }) {
  const open = useContext(PreviewContext)
  return attachments.length > 0 ? <MessageAttachments attachments={attachments} onClick={open} /> : null
}

const ReasoningFold = memo(function ReasoningFold({ text }: { text: string }) {
  const [isOpen, setIsOpen] = useState(false)
  return (
    <div className="my-1 text-xs text-ink-muted">
      <button type="button" aria-expanded={isOpen} onClick={() => setIsOpen((value) => !value)} className="flex items-center gap-1.5 rounded px-1 py-0.5 hover:text-ink focus-visible:outline focus-visible:outline-1">
        <Brain size={12} aria-hidden="true" />
        <ChevronRight size={12} aria-hidden="true" className={isOpen ? "rotate-90 transition-transform" : "transition-transform"} />
        Thinking
      </button>
      <Collapse open={isOpen}><p className="mt-1 whitespace-pre-wrap pl-5 leading-5">{text}</p></Collapse>
    </div>
  )
})

interface ItemContext {
  live: boolean
  fileLinks: FileLinks
  openFile: (path: string, line?: number) => void
}

function renderItem(item: ThreadItem, { live, fileLinks, openFile }: ItemContext): ReactNode {
  switch (item.kind) {
    // The wrapper lets the turn's actions sit on the answer's last line (chat-ui turn.css matches a markdown root inside the content's last child)
    case "assistant": return <div key={item.itemId} className="contents"><LaTeXMarkdown content={item.text} streaming={live} fileLinks={fileLinks} /></div>
    case "reasoning": return <ReasoningFold key={item.itemId} text={item.text} />
    case "toolCall": {
      const call = toolCallOf(item)
      const run = toolRunOf(item, live)
      const row = () => <ToolCallRow call={call} run={run} streaming={live} onOpenFile={openFile} />
      return (
        <Fragment key={item.itemId}>
          {renderToolCall(call, run, row)}
          <ItemImages attachments={imageAttachments(item.result?.images ?? [], item.toolName)} />
        </Fragment>
      )
    }
    case "harness": return isSilentShellItem(item) ? null : (
      <Fragment key={item.itemId}>
        {renderHarnessItem(item, () => unrenderedHarnessItem(item, fileLinks))}
        {piCustomType(item) === FOLD_TYPE && <UnplacedFoldRows itemId={item.itemId} />}
      </Fragment>
    )
    case "subagent": return <p key={item.itemId} className="my-1 text-xs text-ink-muted">{item.label}{item.status && ` · ${item.status}`}</p>
    case "notice": return <p key={item.itemId} className={item.level === "error" ? "my-1 text-xs text-danger" : "my-1 text-xs text-ink-muted"}>{item.text}</p>
    case "uiPart": return <Fragment key={item.itemId}>{renderUiPart(item, () => unrenderedUiPart(item))}</Fragment>
    case "user": return null
  }
}

function processCounts(items: ThreadItem[]): { messageCount: number; toolCallCount: number } {
  const toolCallCount = items.filter((item) => item.kind === "toolCall").length
  return { messageCount: Math.max(1, items.length - toolCallCount), toolCallCount }
}

/** The answer: text stays visible, each run of activity folds into "Process details"; a live turn keeps its last run open. */
function ThreadAnswer({ items: allItems, context }: { items: ThreadItem[]; context: ItemContext }) {
  const { items, pruned } = usePrunedItems(allItems)
  const render = (item: ThreadItem) => renderItem(item, context)
  const rendered: ReactNode[] = []
  let activity: ThreadItem[] = []
  const flush = (isLast: boolean) => {
    const group = activity
    activity = []
    if (group.length === 0) return
    if (context.live && isLast) {
      rendered.push(...renderBoxed(group, pruned, render))
      return
    }
    rendered.push(
      <ProcessDetails key={`activity-${group[0].itemId}`} {...processCounts(group)} forceOpen={group.some((item) => pruned.has(item.itemId))}>
        {() => renderBoxed(group, pruned, render)}
      </ProcessDetails>,
    )
  }
  for (const item of items) {
    if (isActivity(item)) {
      activity.push(item)
      continue
    }
    flush(false)
    rendered.push(...renderBoxed([item], pruned, render))
  }
  flush(true)
  return <>{rendered}</>
}

/** The checkpoint of the turn's last item that has one: where a fork from this turn starts. */
function forkCheckpointOf(items: ThreadItem[]): CheckpointId | undefined {
  return items.findLast((item) => item.checkpointId !== undefined)?.checkpointId
}

function answerText(items: ThreadItem[]): string {
  return items.flatMap((item) => (item.kind === "assistant" ? [item.text] : [])).join("\n\n")
}

const ThreadTurnPreview = memo(function ThreadTurnPreview({ turn, fileLinks }: { turn: ThreadTurn; fileLinks: FileLinks }) {
  const { items } = usePrunedItems(turn.items)
  const process = items.filter(isActivity)
  const text = answerText(items)
  return (
    <TurnPreview tools={[]}>
      {process.length > 0 && <ProcessSummary {...processCounts(process)} />}
      {text && <LaTeXMarkdown content={previewHead(text, PREVIEW_HEAD_CHARS)} fileLinks={fileLinks} />}
    </TurnPreview>
  )
})

/** One open turn; memoized so a streamed delta re-renders the newest turn only. */
const ThreadTurnBody = memo(function ThreadTurnBody({ turn, streaming, fileLinks, openFile, onCollapse, turnActions }: {
  turn: ThreadTurn
  /** The item the running turn still writes, for the newest turn only. */
  streaming: ThreadItem | null
  fileLinks: FileLinks
  openFile: (path: string, line?: number) => void
  onCollapse?: () => void
  turnActions?: ThreadTurnActions
}) {
  const items = streaming ? [...turn.items, streaming] : turn.items
  const { prompt, live } = turn
  const context = { live, fileLinks, openFile }
  const forkCheckpoint = live ? undefined : forkCheckpointOf(turn.items)
  const { onFork, onEdit } = turnActions ?? {}
  const fork = onFork && forkCheckpoint ? () => onFork(forkCheckpoint) : undefined
  const edit = onEdit && prompt && !live ? (text: string) => onEdit(prompt, text) : undefined
  return (
    <>
      {prompt && (
        <TurnQuestion text={prompt.text} live={live} onCollapse={onCollapse} onEdit={edit}>
          <div className="contents"><LaTeXMarkdown content={prompt.text} fileLinks={fileLinks} /></div>
          {prompt.contextLabels.length > 0 && <p className="my-1 text-xs text-ink-faint">{prompt.contextLabels.join(" · ")}</p>}
          <ItemImages attachments={imageAttachments(prompt.images, "image")} />
        </TurnQuestion>
      )}
      {live && items.length === 0 && (
        <TurnSurface>
          <div role="status" className="flex items-center gap-2 text-sm text-ink-faint">
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            Working…
          </div>
        </TurnSurface>
      )}
      {items.length > 0 && (
        <TurnSurface>
          <TurnAnswer text={answerText(items)} live={live} onBranch={fork} branchLabel="Branch session from this point" tail={isActivity(items[items.length - 1]) ? "activity" : "text"}>
            <ThreadAnswer items={items} context={context} />
          </TurnAnswer>
        </TurnSurface>
      )}
    </>
  )
})

/**
 * The turns folded context leaves shown, and the fold rows before a turn (by its key; null: after the last turn).
 * A closed fold hides its turns; a `reveal` into a hidden turn opens the folds over it.
 */
function useFoldedTurns(items: ThreadItem[], turns: ThreadTurn[], reveal: ThreadTranscriptSearch["reveal"]) {
  const promptTurns = useMemo(() => turns.flatMap((turn, index) => (turn.prompt ? [index] : [])), [turns])
  const folds = useMemo(() => threadFoldIndex(items, promptTurns), [items, promptTurns])
  const [openFolds, setOpenFolds] = useState<ReadonlySet<string>>(() => new Set())
  const toggleFold = useCallback((id: string) => setOpenFolds((open) => {
    const next = new Set(open)
    if (!next.delete(id)) next.add(id)
    return next
  }), [])
  const hidden = useMemo(() => hiddenTurns(folds, openFolds), [folds, openFolds])
  const shownTurns = useMemo(() => (hidden.size === 0 ? turns : turns.filter((_, index) => !hidden.has(index))), [turns, hidden])
  const rows = useMemo(() => foldRows(folds, openFolds, turns.length, hidden), [folds, openFolds, turns.length, hidden])
  const turnIndexOf = useMemo(() => new Map(turns.map((turn, index) => [turn.key, index])), [turns])

  const unplacedFolds = useMemo<UnplacedFolds>(() => ({ folds: folds.unplaced, open: openFolds, toggle: toggleFold }), [folds, openFolds, toggleFold])

  // Read when a reveal moves to another turn, not on every new fold: a fold the user closes again stays closed
  const foldsRef = useRef(folds)
  useLayoutEffect(() => { foldsRef.current = folds }, [folds])
  const showTurn = useCallback((turnIndex: number) => setOpenFolds((open) => {
    const missing = foldsCovering(foldsRef.current, turnIndex).filter((id) => !open.has(id))
    return missing.length === 0 ? open : new Set([...open, ...missing])
  }), [])
  const revealedTurn = reveal ? turnIndexOf.get(reveal.key) : undefined
  useLayoutEffect(() => {
    if (revealedTurn !== undefined) showTurn(revealedTurn)
  }, [revealedTurn, showTurn])

  const renderFoldRows = (turnKey: string | null) => {
    const index = turnKey === null ? turns.length : turnIndexOf.get(turnKey)
    const shown = index === undefined ? undefined : rows.get(index)
    return shown?.map((fold) => <FoldRow key={fold.id} fold={fold} open={openFolds.has(fold.id)} onToggle={toggleFold} />)
  }
  return { shownTurns, renderFoldRows, showTurn, unplacedFolds }
}

/** Jumps into a turn: to the first item `isTarget` takes, scrolled to the element `selector` finds. */
type TurnJump = (isTarget: (item: ThreadItem) => boolean, selector: string) => void

/**
 * The column's reveal: a jump (to a pruned call, a factory notice) opens the folds over its turn and holds until the search
 * reveals another hit, else the search's own reveal.
 */
function useTurnJumps(turns: readonly Omit<ThreadTurn, "live">[], showTurn: (turnIndex: number) => void, searchReveal: ThreadTranscriptSearch["reveal"]) {
  const navigationRef = useRef({ turns, searchReveal })
  useLayoutEffect(() => { navigationRef.current = { turns, searchReveal } }, [turns, searchReveal])
  const jumpSeq = useRef(0)
  const [jump, setJump] = useState<{ reveal: ConversationReveal; searchReveal: ThreadTranscriptSearch["reveal"] } | null>(null)
  const jumpTo = useCallback<TurnJump>((isTarget, selector) => {
    const { turns, searchReveal } = navigationRef.current
    const turnIndex = turns.findIndex((turn) => turn.items.some(isTarget))
    if (turnIndex < 0) return
    showTurn(turnIndex)
    // Negative: a search hit's seq counts up from 1, the column reveals once per seq
    jumpSeq.current -= 1
    const scroll = (root: HTMLElement) => {
      const target = root.querySelector(selector)
      target?.scrollIntoView({ block: "center", behavior: "instant" })
      return target !== null
    }
    setJump({ searchReveal, reveal: { key: turns[turnIndex].key, seq: jumpSeq.current, scroll } })
  }, [showTurn])
  const reveal = jump && jump.searchReveal === searchReveal ? jump.reveal : searchReveal
  return { reveal, jumpTo }
}

/** The transcript's pruned context: its index, the model's characters per token and the jump from a summary to its first call. */
function usePrunedStore(turns: readonly Omit<ThreadTurn, "live">[], jumpTo: TurnJump, charsPerToken: number | undefined): PrunedStore {
  const [store] = useState(createPrunedStore)
  const index = useMemo(() => threadPrunedIndex(turns), [turns])
  useLayoutEffect(() => store.setIndex(index), [store, index])
  useLayoutEffect(() => { if (charsPerToken) store.setCharsPerToken(charsPerToken) }, [store, charsPerToken])
  useLayoutEffect(() => store.setReveal((callId) => jumpTo(
    (item) => item.kind === "toolCall" && item.callId === callId,
    `[data-pruned-call~="${CSS.escape(callId)}"]`,
  )), [store, jumpTo])
  return store
}

/** How factory events show: the tab's switch (Alt+V, heard only while `isInteractive`), their files, and a decision's jump to the notice it answers. */
function useFactoryView(items: ThreadItem[], openFile: (path: string, line?: number) => void, jumpTo: TurnJump, isInteractive: boolean): FactoryView {
  const tabId = useTabId()
  const isTabActive = useTabActive()
  const agentText = useTabAgentText(tabId, isTabActive && isInteractive)
  // The notice keys live in one object: a new notice re-renders only the decisions that answer it
  const [notices] = useState(createNoticeKeys)
  const noticeKeys = useMemo(() => {
    const events = items.flatMap((item) => {
      const customType = piCustomType(item)
      return customType ? [{ role: "custom", customType, details: payloadDetails(item) }] : []
    })
    return factoryRulings(events).notices
  }, [items])
  useLayoutEffect(() => notices.set(noticeKeys), [notices, noticeKeys])
  const revealNotice = useCallback((noticeKey: string) => jumpTo(
    (item) => isFactoryNotice(item, noticeKey),
    `[data-factory-notice="${CSS.escape(noticeKey)}"]`,
  ), [jumpTo])
  return useMemo(() => ({ agentText, openFile, revealNotice, notices }), [agentText, openFile, revealNotice, notices])
}

/** A transcript as turn cards; the last turn is live while the thread runs or streams. */
export function ThreadTranscript({ transcript, fileLinks, paddingBottom, onColumnChange, turnActions, search, charsPerToken, interactive = false }: {
  transcript: Transcript
  fileLinks: FileLinks
  paddingBottom?: number
  /** Receives the turn column, which a top bar's model name makes way for. */
  onColumnChange?: (column: HTMLDivElement | null) => void
  turnActions?: ThreadTurnActions
  search?: ThreadTranscriptSearch
  /** The model's characters per token, for the token counts of pruned and folded context; 4 without one. */
  charsPerToken?: number
  /** A live thread's view (not a read-only session file): only then does Alt+V switch the tab's factory events. */
  interactive?: boolean
}) {
  const { items, streaming, status } = transcript
  const isLiveTail = status === "running" || streaming !== null
  const settledTurns = useMemo(() => turnsOf(items), [items])
  const turns = useMemo(
    () => settledTurns.map((turn, index): ThreadTurn => ({ ...turn, live: isLiveTail && index === settledTurns.length - 1 })),
    [settledTurns, isLiveTail],
  )
  const openFile = useCallback((path: string, line?: number) => fileLinks.open(resolveLocalFileHref(path, fileLinks.base) ?? path, line), [fileLinks])
  const [preview, setPreview] = useState<Attachment | null>(null)
  const lastTurn = turns.at(-1)
  const { shownTurns, renderFoldRows, showTurn, unplacedFolds } = useFoldedTurns(items, turns, search?.reveal)
  const { reveal, jumpTo } = useTurnJumps(settledTurns, showTurn, search?.reveal)
  const prunedStore = usePrunedStore(settledTurns, jumpTo, charsPerToken)
  const factoryView = useFactoryView(items, openFile, jumpTo, interactive)
  return (
    <PreviewContext.Provider value={setPreview}>
    <PrunedProvider store={prunedStore}>
    <FactoryViewProvider value={factoryView}>
    <UnplacedFoldsContext.Provider value={unplacedFolds}>
    <OpenFileContext.Provider value={fileLinks}>
      <ConversationColumn
        turns={shownTurns}
        renderBefore={(turn) => renderFoldRows(turn.key)}
        renderPreview={(turn) => <ThreadTurnPreview turn={turn} fileLinks={fileLinks} />}
        renderBody={(turn, _index, collapse) => (
          <ThreadTurnBody turn={turn} streaming={turn === lastTurn ? streaming : null} fileLinks={fileLinks} openFile={openFile} onCollapse={collapse} turnActions={turnActions} />
        )}
        footer={<>
          {renderFoldRows(null)}
          <AttachmentPreview attachment={preview} onClose={() => setPreview(null)} />
        </>}
        paddingBottom={paddingBottom}
        onColumnChange={onColumnChange}
        reveal={reveal}
        scrollRef={search?.scrollRef}
        header={search?.header}
      />
    </OpenFileContext.Provider>
    </UnplacedFoldsContext.Provider>
    </FactoryViewProvider>
    </PrunedProvider>
    </PreviewContext.Provider>
  )
}
