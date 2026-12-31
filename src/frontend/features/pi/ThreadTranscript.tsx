// Draws a thread's items as turn cards with their tool rows, notices and folded context, for a live thread or a read-only
// session file.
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
import { ConversationColumn, type ConversationColumnProps, type ConversationTurn } from "@/features/conversation/ConversationColumn"
import { TurnAnswer, TurnQuestion } from "@/features/conversation/TurnQuestion"
import "@/features/conversation/tools/CodemodeTool"
import { ProcessDetails, ProcessSummary } from "@/features/conversation/tools/ProcessDetails"
import { toolBaseName } from "@/features/conversation/tools/format"
import { ToolCallRow } from "@/features/conversation/tools/ToolCallRow"
import { renderToolCall } from "@/features/conversation/tools/renderers"
import { splitSkill, type SkillBlock } from "@/features/threads/skillText"
import { renderHarnessItem, renderUiPart, type HarnessItem, type UiPartItem } from "@/features/threads/renderers"
import type { ThreadImage, ThreadItem, Transcript } from "@/lib/client"
import { factoryNoticesOf, hasWaveSummary, type FactoryNotice } from "@/lib/domain/factoryNotices"
import "./BrainstormDiffNotice"
import "./FactoryNotices"
import "./FactoryTool"
import "./MemoryTool"
import { FactoryViewProvider, useIsAgentTextShown, type FactoryView } from "./factoryView"
import { FoldRow, foldIndex, foldRows, foldsCovering, hiddenTurns } from "./FoldedContext"
import { FactoryNoticeRows, WaveSummary } from "./FactoryNoticeRows"
import { InjectedContextRow } from "./InjectedContext"
import "./ZettelkastenEdit"
import { OpenFileContext } from "./openFile"
import "./ShellOutput"
import "./ThreadWidgets"
import "./SubagentMessages"
import "./VideoPreview"
import { piCustomText, PLOT_UI_PART_TOOL, threadTurnKey } from "@/lib/domain/threads"
import type { Attachment } from "@/lib/domain/types"
import { useSmoothText } from "@/hooks/useSmoothText"
import { resolveLocalFileHref } from "@/lib/fileLinks"
import { isRecord } from "@/lib/utils"
import type { ToolCall, ToolRun } from "./types"

export type UserItem = Extract<ThreadItem, { kind: "user" }>
type ToolCallItem = Extract<ThreadItem, { kind: "toolCall" }>

const MAX_LABEL_LENGTH = 80
/** Their calls stay between the texts, outside "Process details". */
const ALWAYS_VISIBLE_TOOLS = new Set(["read"])
const PRUNE_TOOL = "context_prune"

/** Actions of a settled turn; an absent one shows no button. */
export interface ThreadTurnActions {
  /** Drops the turn of `prompt` and every later one. */
  onRemoveFrom?: (prompt: UserItem) => void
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

/** The summaries of merged waves among the factory notices `item` injected. */
function waveSummariesOf(item: ThreadItem): { title: string; text: string }[] {
  const notices = item.kind === "contextInjected" ? factoryNoticesOf(item) ?? [] : []
  return notices.filter(hasWaveSummary).map(({ title, body }) => ({ title, text: body }))
}

/** `items` without the traces of pruned context, which tell the user nothing: a pruned call stays an ordinary one. */
function withoutPrunes(items: readonly ThreadItem[]): ThreadItem[] {
  return items.filter((item) => item.kind !== "contextPruned" && !(item.kind === "toolCall" && item.toolName === PRUNE_TOOL))
}

function toolImagesOf(item: ThreadItem): ThreadImage[] {
  return item.kind === "toolCall" ? item.result?.images ?? [] : []
}

const isPlotCall = (item: ThreadItem) => item.kind === "toolCall" && toolBaseName(item.toolName) === PLOT_UI_PART_TOOL

/** Every image of `items` shown as a tile, in their order: those sent and those tools returned. */
function sessionImages(items: readonly ThreadItem[]): Attachment[] {
  return imageAttachments(items.flatMap((item) => {
    if (item.kind === "user") return item.images
    return isPlotCall(item) ? [] : toolImagesOf(item)
  }))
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

function ToolImages({ items }: { items: readonly ThreadItem[] }) {
  const calls = items.filter((item) => toolImagesOf(item).length > 0)
  return calls.length > 0 ? <div className="mb-2"><CallImages calls={calls} /></div> : null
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
    case "harness": return <Fragment key={item.itemId}>{renderHarnessItem(item, () => unrenderedHarnessItem(item, fileLinks))}</Fragment>
    case "contextInjected": return <InjectedContextRow key={item.itemId} item={item} />
    // Drawn between the turns, by `useFoldedTurns`
    case "contextFolded": return null
    // Left out by `withoutPrunes`
    case "contextPruned": return null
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
function ThreadAnswer({ items, context }: { items: ThreadItem[]; context: ItemContext }) {
  const render = (item: ThreadItem) => renderItem(item, context)
  const rendered: ReactNode[] = []
  let activity: ThreadItem[] = []
  let notices: FactoryNotice[] = []
  let noticesKey = ""
  const flushNotices = () => {
    if (notices.length > 0) rendered.push(<FactoryNoticeRows key={`notices-${noticesKey}`} notices={notices} />)
    notices = []
  }
  const flush = (isLast: boolean) => {
    const group = activity
    activity = []
    if (group.length > 0 && context.live && isLast) rendered.push(...group.map(render))
    else if (group.length > 0) {
      rendered.push(
        <ProcessDetails
          key={`activity-${group[0].itemId}`}
          {...processCounts(group)}
          folded={<ToolImages items={group} />}
        >
          {() => group.map(render)}
        </ProcessDetails>,
      )
    }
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
    if (isActivity(item)) {
      activity.push(item)
      continue
    }
    flush(false)
    rendered.push(render(item))
  }
  flushNotices()
  flush(true)
  return <>{rendered}</>
}

/**
 * The keys of the turns whose next one can be removed without them. A prompt that steered a running turn belongs to the same
 * turn of the harness, which is only removed as a whole.
 */
function keysToGoBackTo(turns: readonly ThreadTurn[]): ReadonlySet<string> {
  const endedTurns = turns.filter((turn, index) => {
    const nextTurnId = turns[index + 1]?.prompt?.turnId
    // Not the prompt's: injected context can have started further turns in this card
    const ownTurnId = turn.items.findLast((item) => item.turnId !== undefined)?.turnId ?? turn.prompt?.turnId
    return nextTurnId !== undefined && nextTurnId !== ownTurnId
  })
  return new Set(endedTurns.map((turn) => turn.key))
}

function answerText(items: ThreadItem[]): string {
  return items.flatMap((item) => (item.kind === "assistant" ? [item.text] : [])).join("\n\n")
}

const ThreadTurnPreview = memo(function ThreadTurnPreview({ turn, fileLinks }: { turn: ThreadTurn; fileLinks: FileLinks }) {
  const items = withoutPrunes(turn.items)
  const process = items.filter(isActivity)
  const text = answerText(items)
  return (
    <TurnPreview tools={[]}>
      {process.length > 0 && <ProcessSummary {...processCounts(process)} />}
      <ToolImages items={items} />
      {items.flatMap(waveSummariesOf).map((summary, index) => <WaveSummary key={index} {...summary} />)}
      {text && <LaTeXMarkdown content={previewHead(text, PREVIEW_HEAD_CHARS)} fileLinks={fileLinks} />}
    </TurnPreview>
  )
})

const ThreadTurnBody = memo(function ThreadTurnBody({ turn, canGoBackHere, streaming, fileLinks, openFile, onCollapse, turnActions, laterTurnsOf }: {
  turn: ThreadTurn
  /** Whether the turns after it can be removed. */
  canGoBackHere: boolean
  /** The item the running turn still writes, for the newest turn only. */
  streaming: ThreadItem | null
  fileLinks: FileLinks
  openFile: (path: string, line?: number) => void
  onCollapse?: () => void
  turnActions?: ThreadTurnActions
  /** The turns after the one keyed `key`, which an edit removes too. */
  laterTurnsOf: (key: string) => readonly ThreadTurn[]
}) {
  const items = withoutPrunes(streaming ? [...turn.items, streaming] : turn.items)
  const { prompt, live } = turn
  const context = { live, fileLinks, openFile }
  const { onRemoveFrom, onEdit } = turnActions ?? {}
  const removeLater = onRemoveFrom && canGoBackHere && !live ? () => {
    const firstLaterPrompt = laterTurnsOf(turn.key)[0]?.prompt
    if (firstLaterPrompt) onRemoveFrom(firstLaterPrompt)
  } : undefined
  const settledPrompt = live ? null : prompt
  const { skill, text: promptText } = splitSkill(prompt?.text ?? "")
  const edit = onEdit && settledPrompt ? (text: string) => onEdit(settledPrompt, skill ? `${skill.raw}\n\n${text}` : text) : undefined
  return (
    <>
      {prompt && (
        <TurnQuestion text={promptText} live={live} onCollapse={onCollapse} onEdit={edit} laterTurns={() => laterTurnsOf(turn.key).length}>
          {skill && <SkillFold skill={skill} fileLinks={fileLinks} />}
          {(promptText || !skill) && <div className="contents"><LaTeXMarkdown content={promptText} fileLinks={fileLinks} /></div>}
          {prompt.contextLabels.length > 0 && <p className="my-1 text-xs text-ink-faint">{prompt.contextLabels.join(" · ")}</p>}
          <ItemImages attachments={imageAttachments(prompt.images)} />
        </TurnQuestion>
      )}
      {items.length > 0 && (
        <TurnSurface>
          <TurnAnswer text={answerText(items)} live={live} onRemoveLater={removeLater} laterTurns={() => laterTurnsOf(turn.key).length} tail={isActivity(items[items.length - 1]) ? "activity" : "text"}>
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
  return { shownTurns, renderFoldRows }
}

/** Alt+V switches the tab between cards and the agent's text, heard only while `isInteractive`. */
function useFactoryView(openFile: (path: string, line?: number) => void, isInteractive: boolean): FactoryView {
  const tabId = useTabId()
  const isTabActive = useTabActive()
  const isAgentTextShown = useIsAgentTextShown(tabId, isTabActive && isInteractive)
  return useMemo(() => ({ isAgentTextShown, openFile }), [isAgentTextShown, openFile])
}

/** Answers the turns after the one with a given key. Never changes, so a new turn does not re-render the settled ones. */
function useLaterTurns(turns: readonly ThreadTurn[]): (key: string) => readonly ThreadTurn[] {
  const turnsRef = useRef(turns)
  useLayoutEffect(() => { turnsRef.current = turns }, [turns])
  return useCallback((key: string) => {
    const index = turnsRef.current.findIndex((turn) => turn.key === key)
    return index < 0 ? [] : turnsRef.current.slice(index + 1)
  }, [])
}

/** The last turn is live while the thread runs or streams. */
export function ThreadTranscript({ transcript, fileLinks, paddingBottom, onColumnChange, turnActions, search, onLoadEarlier, waiting, interactive = false }: {
  transcript: Transcript
  fileLinks: FileLinks
  paddingBottom?: number
  onColumnChange?: (column: HTMLDivElement | null) => void
  turnActions?: ThreadTurnActions
  search?: ThreadTranscriptSearch
  /** Loads the items before the transcript's first one; unset when it is whole. */
  onLoadEarlier?: () => void
  /** What waits for the user, after the last turn. */
  waiting?: ReactNode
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
  const { shownTurns, renderFoldRows } = useFoldedTurns(items, turns, search?.reveal)
  const laterTurnsOf = useLaterTurns(turns)
  const goBackKeys = useMemo(() => keysToGoBackTo(turns), [turns])
  const factoryView = useFactoryView(openFile, interactive)
  return (
    <PreviewContext.Provider value={setPreview}>
    <FactoryViewProvider value={factoryView}>
    <OpenFileContext.Provider value={fileLinks}>
      <ConversationColumn
        turns={shownTurns}
        renderBefore={(turn) => renderFoldRows(turn.key)}
        renderPreview={(turn) => <ThreadTurnPreview turn={turn} fileLinks={fileLinks} />}
        searchText={(turn) => `${splitSkill(turn.prompt?.text ?? "").text}\n\n${answerText(turn.items)}`}
        renderBody={(turn, _index, collapse) => (
          <ThreadTurnBody turn={turn} canGoBackHere={goBackKeys.has(turn.key)} streaming={turn === lastTurn ? streaming : null} fileLinks={fileLinks} openFile={openFile} onCollapse={collapse} turnActions={turnActions} laterTurnsOf={laterTurnsOf} />
        )}
        footer={<>
          {renderFoldRows(null)}
          {waiting}
          <AttachmentPreview attachment={preview} onClose={() => setPreview(null)} browsing={preview ? { images: sessionImages(items), onSelect: setPreview } : undefined} />
        </>}
        paddingBottom={paddingBottom}
        onColumnChange={onColumnChange}
        reveal={search?.reveal}
        onLoadEarlier={onLoadEarlier}
        scrollRef={search?.scrollRef}
        header={search?.header}
      />
    </OpenFileContext.Provider>
    </FactoryViewProvider>
    </PreviewContext.Provider>
  )
}
