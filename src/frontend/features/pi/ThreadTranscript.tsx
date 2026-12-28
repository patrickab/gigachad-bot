// Draws a thread's items as turn cards with their tool rows, notices and folded or pruned context, for a live thread or a
// read-only session file.
// - Importing this module registers the item, tool and UI part renderers it draws with
// - A turn is identified by the prompt that opens it. An unchanged turn stays the same object, so an event renders only the turn
//   it changes: what a turn draws may depend only on that turn and on contexts and stores it subscribes to
"use client"

import "@gigachad/chat-ui/turn.css"
import { createContext, Fragment, memo, useCallback, useContext, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { useTabActive, useTabId } from "@/contexts/TabContext"
import { Brain, ChevronRight, Sparkles, type LucideIcon } from "lucide-react"
import { PREVIEW_HEAD_CHARS, previewHead, TurnPreview, TurnSurface } from "@gigachad/chat-ui"
import { LaTeXMarkdown, type FileLinks } from "@/components/content/LaTeXMarkdown"
import { PlotDraft } from "@/components/content/PlotDraft"
import { Collapse } from "@/components/ui/Collapse"
import { MessageAttachments } from "@/features/conversation/MessageAttachments"
import { AttachmentPreview } from "@/features/conversation/preview/AttachmentPreview"
import { ConversationColumn, type ConversationColumnProps, type ConversationReveal, type ConversationTurn } from "@/features/conversation/ConversationColumn"
import { TurnAnswer, TurnQuestion } from "@/features/conversation/TurnQuestion"
import "@/features/conversation/tools/CodemodeTool"
import { ProcessDetails, ProcessSummary } from "@/features/conversation/tools/ProcessDetails"
import { toolBaseName } from "@/features/conversation/tools/format"
import { ToolCallRow } from "@/features/conversation/tools/ToolCallRow"
import { renderToolCall } from "@/features/conversation/tools/renderers"
import { splitSkill, type SkillBlock } from "@/features/threads/skillText"
import { renderHarnessItem, renderUiPart, type HarnessItem, type UiPartItem } from "@/features/threads/renderers"
import type { CheckpointId, ThreadImage, ThreadItem, Transcript } from "@/lib/client"
import { factoryNoticesOf, hasWaveSummary, type FactoryNotice } from "@/lib/domain/factoryNotices"
import "./BrainstormDiffNotice"
import { factoryCard } from "./factoryCard"
import "./FactoryNotices"
import "./FactoryTool"
import { createNoticeKeys, FactoryViewProvider, useIsAgentTextShown, type FactoryView } from "./factoryView"
import { FoldRow, foldIndex, foldRows, foldsCovering, hiddenTurns } from "./FoldedContext"
import { FactoryNoticeRows, WaveSummary } from "./FactoryNoticeRows"
import { InjectedContextRow } from "./InjectedContext"
import "./MemoryTool"
import "./ZettelkastenEdit"
import { OpenFileContext } from "./openFile"
import { createPrunedStore, PrunedBox, PrunedProvider, prunedIndex, PrunedSummaryRow, usePrunedStates, type PrunedState, type PrunedStore } from "./PrunedContext"
import "./ShellOutput"
import "./ThreadWidgets"
import "./SubagentMessages"
import "./VideoPreview"
import { isSilentShellNotice } from "./ShellNotices"
import { piCustomText, PLOT_UI_PART_TOOL, threadTurnKey } from "@/lib/domain/threads"
import type { Attachment } from "@/lib/domain/types"
import { useSmoothText } from "@/hooks/useSmoothText"
import { resolveLocalFileHref } from "@/lib/fileLinks"
import { isRecord } from "@/lib/utils"
import type { CustomMessage, ToolCall, ToolRun } from "./types"

export type UserItem = Extract<ThreadItem, { kind: "user" }>
type ToolCallItem = Extract<ThreadItem, { kind: "toolCall" }>

const MAX_LABEL_LENGTH = 80
/** Their calls stay between the texts, outside "Process details". */
const ALWAYS_VISIBLE_TOOLS = new Set(["read"])

/** Actions of a settled turn; an absent one shows no button. */
export interface ThreadTurnActions {
  /** Branches a new thread off the state in which the turn ended. */
  onFork?: (checkpointId: CheckpointId) => void
  /** Replaces `prompt` by `text`, dropping its turn and every later one. */
  onEdit?: (prompt: UserItem, text: string) => void
}

/** A search in the transcript: the hit to reveal, the scroll root it is painted in and the bar above the turns. */
export type ThreadTranscriptSearch = Pick<ConversationColumnProps<ConversationTurn>, "reveal" | "scrollRef" | "header">

/** `prompt` is null for the items before the first prompt. */
interface ThreadTurn extends ConversationTurn {
  prompt: UserItem | null
  items: ThreadItem[]
}

function clip(text: string): string {
  const firstLine = text.trim().split("\n")[0] ?? ""
  return firstLine.length <= MAX_LABEL_LENGTH ? firstLine : `${firstLine.slice(0, MAX_LABEL_LENGTH)}\u2026`
}

function turnLabel(prompt: UserItem): string {
  const { skill, text } = splitSkill(prompt.text)
  return clip(text) || (skill ? `$${skill.name}` : "(empty)")
}

function turnsOf(items: ThreadItem[], isLiveTail: boolean): ThreadTurn[] {
  const turns: ThreadTurn[] = []
  for (const item of items) {
    if (item.kind === "user") {
      turns.push({ key: threadTurnKey(item), label: turnLabel(item), prompt: item, items: [], live: false })
      continue
    }
    if (turns.length === 0) turns.push({ key: threadTurnKey(item), label: "", prompt: null, items: [], live: false })
    turns.at(-1)!.items.push(item)
  }
  const lastTurn = turns.at(-1)
  if (lastTurn) lastTurn.live = isLiveTail
  return turns
}

function isSameTurn(first: ThreadTurn, second: ThreadTurn): boolean {
  return first.key === second.key && first.live === second.live && first.prompt === second.prompt
    && first.items.length === second.items.length && first.items.every((item, index) => item === second.items[index])
}

/** `turnsOf` for one transcript over time: an unchanged turn is the same object as in the previous call, so its memos hold. */
function createTurnReader(): typeof turnsOf {
  let previousTurns = new Map<string, ThreadTurn>()
  return (items, isLiveTail) => {
    const turns = turnsOf(items, isLiveTail).map((turn) => {
      const previousTurn = previousTurns.get(turn.key)
      return previousTurn && isSameTurn(previousTurn, turn) ? previousTurn : turn
    })
    previousTurns = new Map(turns.map((turn) => [turn.key, turn]))
    return turns
  }
}

function isActivity(item: ThreadItem): boolean {
  return item.kind === "reasoning" || (item.kind === "toolCall" && !ALWAYS_VISIBLE_TOOLS.has(item.toolName))
}

/** Numbered, as the strip tells its images apart by their names. */
function imageAttachments(images: readonly (ThreadImage & { source?: string })[]): Attachment[] {
  return images.map((image, index) => ({ name: `${image.source ?? "image"}-${index + 1}`, mime: image.mimeType, url: image.url, thumbUrl: image.thumbUrl, active: true }))
}

function toolCallOf(item: ToolCallItem): ToolCall {
  const call: ToolCall = { type: "toolCall", id: item.callId, name: item.toolName, arguments: isRecord(item.args) ? item.args : {} }
  return item.nestedCalls ? { ...call, nestedCalls: item.nestedCalls } : call
}

/** One run per finished call: a tool row's memo compares runs by identity. */
const finishedRuns = new WeakMap<ToolCallItem, ToolRun>()

function toolRunOf(item: ToolCallItem, isTurnRunning: boolean): ToolRun | undefined {
  if (!item.result) {
    const output = item.liveOutput === undefined ? undefined : { content: [{ type: "text" as const, text: item.liveOutput }] }
    return isTurnRunning ? { result: output, isError: false, running: true, ...(item.startedAt !== undefined && { startedAt: item.startedAt }) } : undefined
  }
  const knownRun = finishedRuns.get(item)
  if (knownRun) return knownRun
  const { content, shortened, diff, card, durationMs, isError } = item.result
  const result = { content: [{ type: "text" as const, text: content }], details: { diff, card }, shortened }
  const run = { result, isError, running: false, ...(durationMs !== undefined && { durationMs }) }
  finishedRuns.set(item, run)
  return run
}

function isSilentShellItem(item: HarnessItem): boolean {
  if (item.type !== "custom/interactive-shell-transfer" || !isRecord(item.payload)) return false
  return isSilentShellNotice({ role: "custom", customType: "interactive-shell-transfer", details: item.payload.details } as CustomMessage)
}

/** A harness item no renderer took: a displayed Pi `custom/*` message's text, nothing else. */
function unrenderedHarnessItem(item: HarnessItem, fileLinks: FileLinks): ReactNode {
  if (!item.type.startsWith("custom/") || !isRecord(item.payload) || item.payload.display === false) return null
  const text = piCustomText(item.payload.content)
  return text ? <LaTeXMarkdown content={text} fileLinks={fileLinks} /> : null
}

function unrenderedUiPart(part: UiPartItem): ReactNode {
  const text = typeof part.content === "string" ? part.content : JSON.stringify(part.content, null, 2)
  return <pre className="my-1 max-h-64 overflow-auto whitespace-pre-wrap font-mono text-xs text-ink-subtle">{text}</pre>
}

function piCustomType(item: ThreadItem): string | undefined {
  const isPiCustom = item.kind === "harness" && item.harness === "pi" && item.type.startsWith("custom/")
  return isPiCustom ? item.type.slice("custom/".length) : undefined
}

function payloadDetails(item: ThreadItem): unknown {
  return item.kind === "harness" && isRecord(item.payload) ? item.payload.details : undefined
}

/** The key of a factory notice shown as a card, undefined for every other item. */
function factoryNoticeKey(item: ThreadItem): string | undefined {
  const details = piCustomType(item) === "factory-notice" ? payloadDetails(item) : undefined
  if (!isRecord(details) || typeof details.key !== "string") return undefined
  return factoryCard(details) ? details.key : undefined
}

/** The summaries of merged waves in `item`: a notice's text, or in older sessions its card. */
function waveSummariesOf(item: ThreadItem): { title: string; text: string }[] {
  if (item.kind === "contextInjected") {
    const notices = factoryNoticesOf(item) ?? []
    return notices.filter(hasWaveSummary).map(({ title, body }) => ({ title, text: body }))
  }
  const card = piCustomType(item) === "factory-notice" ? factoryCard(payloadDetails(item)) : null
  return typeof card?.summary === "string" ? [{ title: card.title, text: card.summary }] : []
}

/** By item id: the pruned calls, with their call id, and the reasoning of their messages. */
type PrunedItems = ReadonlyMap<string, PrunedState & { callId?: string }>

const NO_PRUNED_ITEMS: PrunedItems = new Map()

/**
 * For each item id, the id of the item that starts its assistant message. Items carry no message id, so their order decides:
 * reasoning or text after anything else starts the next message.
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

function toolImagesOf(item: ThreadItem): ThreadImage[] {
  return item.kind === "toolCall" ? item.result?.images ?? [] : []
}

const isPlotCall = (item: ThreadItem) => item.kind === "toolCall" && toolBaseName(item.toolName) === PLOT_UI_PART_TOOL

/**
 * `items` without the pruned ones whose summary is closed, except calls with images, of which only the images show.
 * `pruned` holds the state of every pruned item.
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
  return { items: items.filter((item) => !isHiddenCall(item, pruned) || toolImagesOf(item).length > 0), pruned }
}

function isHiddenCall(item: ThreadItem, pruned: PrunedItems): boolean {
  return pruned.get(item.itemId)?.open === false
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
    const isSameSummary = run.length > 0 && pruned.get(run[0].itemId)!.summaryId === state?.summaryId
    if (!isSameSummary) closeRun()
    if (state) run.push(item)
    else rendered.push(render(item))
  }
  closeRun()
  return rendered
}

const PreviewContext = createContext<(attachment: Attachment) => void>(() => {})

function ItemImages({ attachments }: { attachments: Attachment[] }) {
  const open = useContext(PreviewContext)
  return attachments.length > 0 ? <MessageAttachments attachments={attachments} onClick={open} /> : null
}

/** The images `calls` returned in one strip, plot drafts as plots. */
function CallImages({ calls }: { calls: readonly ThreadItem[] }) {
  const [plots, others] = [calls.filter(isPlotCall), calls.filter((call) => !isPlotCall(call))]
  return (
    <>
      <ItemImages attachments={imageAttachments(others.flatMap((call) => toolImagesOf(call).map((image) => ({ ...image, source: call.kind === "toolCall" ? call.toolName : undefined }))))} />
      {plots.flatMap(toolImagesOf).map((image) => <PlotDraft key={image.url} url={image.url} name="plot draft" />)}
    </>
  )
}

/** The tool images of `items`, those of pruned calls in one box per summary. */
function ToolImages({ items, pruned }: { items: readonly ThreadItem[]; pruned: PrunedItems }) {
  const callsBySummary = Map.groupBy(items.filter((item) => toolImagesOf(item).length > 0), (item) => pruned.get(item.itemId)?.summaryId)
  return [...callsBySummary].map(([summaryId, calls]) => {
    const strip = <div className="mb-2"><CallImages calls={calls} /></div>
    if (summaryId === undefined) return <Fragment key="shown">{strip}</Fragment>
    return <PrunedBox key={summaryId} callIds={calls.flatMap((call) => pruned.get(call.itemId)?.callId ?? [])}>{strip}</PrunedBox>
  })
}

function Fold({ icon: Icon, label, children }: { icon: LucideIcon; label: ReactNode; children: ReactNode }) {
  const [isOpen, setIsOpen] = useState(false)
  return (
    <div className="my-1 text-xs text-ink-muted">
      <button type="button" aria-expanded={isOpen} onClick={() => setIsOpen((value) => !value)} className="flex items-center gap-1.5 rounded px-1 py-0.5 hover:text-ink">
        <Icon size={12} aria-hidden="true" />
        <ChevronRight size={12} aria-hidden="true" className={isOpen ? "rotate-90 transition-transform" : "transition-transform"} />
        {label}
      </button>
      <Collapse open={isOpen}>{children}</Collapse>
    </div>
  )
}

const ReasoningFold = memo(function ReasoningFold({ text }: { text: string }) {
  return <Fold icon={Brain} label="Thinking"><div className="mt-1 pl-5"><LaTeXMarkdown content={text} compact /></div></Fold>
})

function SkillFold({ skill, fileLinks }: { skill: SkillBlock; fileLinks: FileLinks }) {
  return <Fold icon={Sparkles} label={`Skill · ${skill.name}`}><div className="mt-1 pl-5"><LaTeXMarkdown content={skill.body} fileLinks={fileLinks} /></div></Fold>
}

interface ItemContext {
  live: boolean
  fileLinks: FileLinks
  openFile: (path: string, line?: number) => void
}

function AnswerText({ text, live, fileLinks }: { text: string; live: boolean; fileLinks: FileLinks }) {
  return <LaTeXMarkdown outline content={useSmoothText(text)} streaming={live} fileLinks={fileLinks} />
}

function renderItem(item: ThreadItem, { live, fileLinks, openFile }: ItemContext): ReactNode {
  switch (item.kind) {
    // The wrapper lets the turn's actions sit on the answer's last line (chat-ui turn.css matches a markdown root inside the content's last child)
    case "assistant": return <div key={item.itemId} className="contents"><AnswerText text={item.text} live={live} fileLinks={fileLinks} /></div>
    case "reasoning": return <ReasoningFold key={item.itemId} text={item.text} />
    case "toolCall": {
      const call = toolCallOf(item)
      const run = toolRunOf(item, live)
      const row = () => <ToolCallRow call={call} run={run} streaming={live} onOpenFile={openFile} />
      return (
        <Fragment key={item.itemId}>
          {renderToolCall(call, run, row)}
          <CallImages calls={[item]} />
        </Fragment>
      )
    }
    case "harness": return isSilentShellItem(item) ? null : (
      <Fragment key={item.itemId}>{renderHarnessItem(item, () => unrenderedHarnessItem(item, fileLinks))}</Fragment>
    )
    case "contextPruned": return <PrunedSummaryRow key={item.itemId} item={item} />
    case "contextInjected": return <InjectedContextRow key={item.itemId} item={item} />
    // Drawn between the turns, by `useFoldedTurns`
    case "contextFolded": return null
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

/** Text and tool images stay visible, each run of activity folds into "Process details"; a live turn keeps its last run open. */
function ThreadAnswer({ items: allItems, context }: { items: ThreadItem[]; context: ItemContext }) {
  const { items, pruned } = usePrunedItems(allItems)
  const render = (item: ThreadItem) => renderItem(item, context)
  const rendered: ReactNode[] = []
  let activity: ThreadItem[] = []
  let hiddenCalls: ThreadItem[] = []
  let notices: FactoryNotice[] = []
  let noticesKey = ""
  const flushNotices = () => {
    if (notices.length > 0) rendered.push(<FactoryNoticeRows key={`notices-${noticesKey}`} notices={notices} />)
    notices = []
  }
  const flush = (isLast: boolean) => {
    const group = activity
    const hidden = hiddenCalls
    activity = []
    hiddenCalls = []
    if (group.length > 0 && context.live && isLast) rendered.push(...renderBoxed(group, pruned, render))
    else if (group.length > 0) {
      rendered.push(
        <ProcessDetails
          key={`activity-${group[0].itemId}`}
          {...processCounts(group)}
          forceOpen={group.some((item) => pruned.has(item.itemId))}
          folded={<ToolImages items={group} pruned={pruned} />}
        >
          {() => renderBoxed(group, pruned, render)}
        </ProcessDetails>,
      )
    }
    if (hidden.length > 0) rendered.push(<ToolImages key={`images-${hidden[0].itemId}`} items={hidden} pruned={pruned} />)
  }
  for (const item of items) {
    const itemNotices = item.kind === "contextInjected" ? factoryNoticesOf(item) : null
    if (itemNotices) {
      flush(false)
      if (notices.length === 0) noticesKey = item.itemId
      notices.push(...itemNotices)
      continue
    }
    flushNotices()
    if (isHiddenCall(item, pruned)) {
      hiddenCalls.push(item)
      continue
    }
    if (isActivity(item)) {
      activity.push(item)
      continue
    }
    flush(false)
    rendered.push(...renderBoxed([item], pruned, render))
  }
  flushNotices()
  flush(true)
  return <>{rendered}</>
}

function forkCheckpointOf(items: ThreadItem[]): CheckpointId | undefined {
  return items.findLast((item) => item.checkpointId !== undefined)?.checkpointId
}

function answerText(items: ThreadItem[]): string {
  return items.flatMap((item) => (item.kind === "assistant" ? [item.text] : [])).join("\n\n")
}

const ThreadTurnPreview = memo(function ThreadTurnPreview({ turn, fileLinks }: { turn: ThreadTurn; fileLinks: FileLinks }) {
  const { items, pruned } = usePrunedItems(turn.items)
  const process = items.filter((item) => isActivity(item) && !isHiddenCall(item, pruned))
  const text = answerText(items)
  return (
    <TurnPreview tools={[]}>
      {process.length > 0 && <ProcessSummary {...processCounts(process)} />}
      <ToolImages items={items} pruned={pruned} />
      {items.flatMap(waveSummariesOf).map((summary, index) => <WaveSummary key={index} {...summary} />)}
      {text && <LaTeXMarkdown content={previewHead(text, PREVIEW_HEAD_CHARS)} fileLinks={fileLinks} />}
    </TurnPreview>
  )
})

const ThreadTurnBody = memo(function ThreadTurnBody({ turn, streaming, fileLinks, openFile, onCollapse, turnActions, laterTurnsOf }: {
  turn: ThreadTurn
  /** The item the running turn still writes, for the newest turn only. */
  streaming: ThreadItem | null
  fileLinks: FileLinks
  openFile: (path: string, line?: number) => void
  onCollapse?: () => void
  turnActions?: ThreadTurnActions
  /** The number of turns after the one keyed `key`, which an edit removes too. */
  laterTurnsOf: (key: string) => number
}) {
  const items = streaming ? [...turn.items, streaming] : turn.items
  const { prompt, live } = turn
  const context = { live, fileLinks, openFile }
  const forkCheckpoint = live ? undefined : forkCheckpointOf(turn.items)
  const { onFork, onEdit } = turnActions ?? {}
  const fork = onFork && forkCheckpoint ? () => onFork(forkCheckpoint) : undefined
  const settledPrompt = live ? null : prompt
  const { skill, text: promptText } = splitSkill(prompt?.text ?? "")
  const edit = onEdit && settledPrompt ? (text: string) => onEdit(settledPrompt, skill ? `${skill.raw}\n\n${text}` : text) : undefined
  return (
    <>
      {prompt && (
        <TurnQuestion text={promptText} live={live} onCollapse={onCollapse} onEdit={edit} laterTurns={() => laterTurnsOf(turn.key)}>
          {skill && <SkillFold skill={skill} fileLinks={fileLinks} />}
          {(promptText || !skill) && <div className="contents"><LaTeXMarkdown content={promptText} fileLinks={fileLinks} /></div>}
          {prompt.contextLabels.length > 0 && <p className="my-1 text-xs text-ink-faint">{prompt.contextLabels.join(" · ")}</p>}
          <ItemImages attachments={imageAttachments(prompt.images)} />
        </TurnQuestion>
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
 * The turns outside closed folds, and the fold rows before a turn (null: after the last one). A `reveal` into a hidden turn
 * opens the folds over it.
 */
function useFoldedTurns(items: ThreadItem[], turns: ThreadTurn[], reveal: ThreadTranscriptSearch["reveal"]) {
  const turnOfItem = useMemo(() => new Map(turns.flatMap((turn, index) => {
    const turnItems = turn.prompt ? [turn.prompt, ...turn.items] : turn.items
    return turnItems.map((item) => [item.itemId, index] as const)
  })), [turns])
  const folds = useMemo(() => foldIndex(items, turnOfItem), [items, turnOfItem])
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
  return { shownTurns, renderFoldRows, showTurn }
}

/** Reveals the turn of the first item `isTarget` takes and scrolls to the element `selector` finds. */
type TurnJump = (isTarget: (item: ThreadItem) => boolean, selector: string) => void

/**
 * `reveal` is the last jump, which opens the folds over its turn, until the search reveals another hit; else the search's.
 */
function useTurnJumps(turns: readonly ThreadTurn[], showTurn: (turnIndex: number) => void, searchReveal: ThreadTranscriptSearch["reveal"]) {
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

function usePrunedStore(turns: readonly ThreadTurn[], jumpTo: TurnJump): PrunedStore {
  const [store] = useState(createPrunedStore)
  const index = useMemo(() => prunedIndex(turns), [turns])
  useLayoutEffect(() => store.setIndex(index), [store, index])
  useLayoutEffect(() => store.setReveal((callId) => jumpTo(
    (item) => item.kind === "toolCall" && item.callId === callId,
    `[data-pruned-call~="${CSS.escape(callId)}"]`,
  )), [store, jumpTo])
  return store
}

/** Alt+V switches the tab between cards and the agent's text, heard only while `isInteractive`. */
function useFactoryView(items: ThreadItem[], openFile: (path: string, line?: number) => void, jumpTo: TurnJump, isInteractive: boolean): FactoryView {
  const tabId = useTabId()
  const isTabActive = useTabActive()
  const isAgentTextShown = useIsAgentTextShown(tabId, isTabActive && isInteractive)
  // One object for all keys: a new notice re-renders only the decisions that answer it
  const [notices] = useState(createNoticeKeys)
  const noticeKeys = useMemo(() => new Set(items.flatMap((item) => factoryNoticeKey(item) ?? [])), [items])
  useLayoutEffect(() => notices.set(noticeKeys), [notices, noticeKeys])
  const revealNotice = useCallback((noticeKey: string) => jumpTo(
    (item) => factoryNoticeKey(item) === noticeKey,
    `[data-factory-notice="${CSS.escape(noticeKey)}"]`,
  ), [jumpTo])
  return useMemo(() => ({ isAgentTextShown, openFile, revealNotice, notices }), [isAgentTextShown, openFile, revealNotice, notices])
}

/** Counts the turns after the one with a given key. Never changes, so a new turn does not re-render the settled ones. */
function useLaterTurns(turns: readonly ThreadTurn[]): (key: string) => number {
  const keysRef = useRef<string[]>([])
  useLayoutEffect(() => { keysRef.current = turns.map((turn) => turn.key) }, [turns])
  return useCallback((key: string) => {
    const index = keysRef.current.indexOf(key)
    return index < 0 ? 0 : keysRef.current.length - 1 - index
  }, [])
}

/** The last turn is live while the thread runs or streams. */
export function ThreadTranscript({ transcript, fileLinks, paddingBottom, onColumnChange, turnActions, search, onLoadEarlier, interactive = false }: {
  transcript: Transcript
  fileLinks: FileLinks
  paddingBottom?: number
  onColumnChange?: (column: HTMLDivElement | null) => void
  turnActions?: ThreadTurnActions
  search?: ThreadTranscriptSearch
  /** Loads the items before the transcript's first one; unset when it is whole. */
  onLoadEarlier?: () => void
  /** Unset for a read-only session file: Alt+V then switches nothing. */
  interactive?: boolean
}) {
  const { items, streaming, status } = transcript
  const isLiveTail = status === "running" || streaming !== null
  const [readTurns] = useState(createTurnReader)
  const turns = useMemo(() => readTurns(items, isLiveTail), [readTurns, items, isLiveTail])
  const openFile = useCallback((path: string, line?: number) => fileLinks.open(resolveLocalFileHref(path, fileLinks.base) ?? path, line), [fileLinks])
  const [preview, setPreview] = useState<Attachment | null>(null)
  const lastTurn = turns.at(-1)
  const { shownTurns, renderFoldRows, showTurn } = useFoldedTurns(items, turns, search?.reveal)
  const { reveal, jumpTo } = useTurnJumps(turns, showTurn, search?.reveal)
  const prunedStore = usePrunedStore(turns, jumpTo)
  const laterTurnsOf = useLaterTurns(turns)
  const factoryView = useFactoryView(items, openFile, jumpTo, interactive)
  return (
    <PreviewContext.Provider value={setPreview}>
    <PrunedProvider store={prunedStore}>
    <FactoryViewProvider value={factoryView}>
    <OpenFileContext.Provider value={fileLinks}>
      <ConversationColumn
        turns={shownTurns}
        renderBefore={(turn) => renderFoldRows(turn.key)}
        renderPreview={(turn) => <ThreadTurnPreview turn={turn} fileLinks={fileLinks} />}
        searchText={(turn) => `${splitSkill(turn.prompt?.text ?? "").text}\n\n${answerText(turn.items)}`}
        renderBody={(turn, _index, collapse) => (
          <ThreadTurnBody turn={turn} streaming={turn === lastTurn ? streaming : null} fileLinks={fileLinks} openFile={openFile} onCollapse={collapse} turnActions={turnActions} laterTurnsOf={laterTurnsOf} />
        )}
        footer={<>
          {renderFoldRows(null)}
          <AttachmentPreview attachment={preview} onClose={() => setPreview(null)} />
        </>}
        paddingBottom={paddingBottom}
        onColumnChange={onColumnChange}
        reveal={reveal}
        onLoadEarlier={onLoadEarlier}
        scrollRef={search?.scrollRef}
        header={search?.header}
      />
    </OpenFileContext.Provider>
    </FactoryViewProvider>
    </PrunedProvider>
    </PreviewContext.Provider>
  )
}
