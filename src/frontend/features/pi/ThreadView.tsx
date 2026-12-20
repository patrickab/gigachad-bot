// The docked thread view (contract thread-view-docked): one agent thread in a side panel (a workbench chat), on any harness, read
// through `features/threads` and drawn with the Pi tab's components (turn cards, tool rows, `PiComposer`), so it looks like `PiSessionView`.
// - Turns start at each user item; reasoning and tool calls (`read` aside) fold into "Process details", the live turn's last run stays open
// - Harness items render through the item renderer registry (`features/threads/renderers.ts`); an unregistered Pi `custom/*` item shows
//   its text when displayed, every other unregistered one nothing (widgets feed the roster)
// - Model and thinking reach the header (`renderHeader`) as Pi model controls: a Pi model's slug is `<provider>/<id>`, which the catalog
//   dropdown names it by; a model of another harness has no catalog entry and shows in no dropdown
// - The composer: a listed `/command` runs as a harness command, `/compact` as Pi's; `!` shell commands have no engine operation and
//   are refused with a notice. Images go as base64 (`OutgoingImage`)
// - Data only through `features/threads`, except the command list (`fetchThreadCommands`), for which it has no hook yet
"use client"

import "@gigachad/chat-ui/turn.css"
import { createContext, Fragment, memo, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { Brain, ChevronRight } from "lucide-react"
import { PREVIEW_HEAD_CHARS, previewHead, TurnPreview, TurnSurface } from "@gigachad/chat-ui"
import { LaTeXMarkdown, type FileLinks } from "@/components/content/LaTeXMarkdown"
import { Collapse } from "@/components/ui/Collapse"
import type { StatusTone } from "@/components/ui/StatusDot"
import { useLoaded } from "@/hooks/useLoaded"
import { ComposerDock, useComposerDock } from "@/features/chat/ComposerDock"
import { MessageAttachments } from "@/features/chat/messages/MessageAttachments"
import { AttachmentPreview } from "@/features/chat/preview/AttachmentPreview"
import { ConversationColumn, type ConversationTurn } from "@/features/conversation/ConversationColumn"
import { TurnAnswer, TurnQuestion } from "@/features/conversation/TurnQuestion"
import { ProcessDetails, ProcessSummary } from "@/features/conversation/tools/ProcessDetails"
import { ToolCallRow } from "@/features/conversation/tools/ToolCallRow"
import { renderToolCall } from "@/features/conversation/tools/renderers"
import { useOpenFile } from "@/features/editor/FilePanel"
import { SecretRequestCard } from "@/features/threads/SecretRequestCard"
import { useHarnesses } from "@/features/threads/threadLists"
import { renderHarnessItem, type HarnessItem } from "@/features/threads/renderers"
import type { ContextUsage, Dialog, Harness, Model, ModelRef, SendMode, ThreadCommand, ThreadImage, ThreadItem, ThreadSummary, Transcript } from "@/features/threads/types"
import type { ExtensionDialog } from "./types"
import { useThread } from "@/features/threads/useThread"
import "./BrainstormDiffNotice"
import "./FactoryNotices"
import "./PrunedContext"
import "./SubagentMessages"
import "./VideoPreview"
import { isSilentShellNotice } from "./ShellNotices"
import { useThreadSecrets } from "@/features/threads/useThreadSecrets"
import { fetchThreadCommands } from "@/lib/backend/api"
import type { Attachment } from "@/lib/domain/types"
import { resolveLocalFileHref } from "@/lib/fileLinks"
import { isRecord } from "@/lib/utils"
import { PiComposer, type PiInsertion, type PiSubmit } from "./PiComposer"
import { clampThinking, withLead } from "./PiTab"
import type { PiPanelHeader, PiUsageStats } from "./PiTopBar"
import type { AgentMessage, PiCommand, PiModel, ToolCall, ToolRun } from "./types"

/** What a thread view's header shows and changes: `PiPanelBar`'s header plus the thread itself, null until first read. */
export type ThreadHeaderProps = PiPanelHeader & { summary: ThreadSummary | null }

type Notice = { id: string; text: string; tone: "info" | "warning" | "error" }
type UserItem = Extract<ThreadItem, { kind: "user" }>
type ToolCallItem = Extract<ThreadItem, { kind: "toolCall" }>

const EMPTY_QUEUE = { steering: [], followUp: [] }
const NO_STATUS_LINES = {}
const MAX_LABEL_LENGTH = 80
/** Calls of these tools are always visible between the texts, never folded (a `read` shows what the agent looked at). */
const ALWAYS_VISIBLE_TOOLS = new Set(["read"])
const SHELL_REFUSAL = "Shell commands (!) are not available in this chat"

function messageOf(reason: unknown): string {
  return reason instanceof Error ? reason.message : String(reason)
}

// ---- Transcript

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

/** The text of a Pi custom message's `content`: a string, or the text blocks of a block list. */
function customText(content: unknown): string {
  if (typeof content === "string") return content
  if (!Array.isArray(content)) return ""
  return content.flatMap((block) => (isRecord(block) && block.type === "text" && typeof block.text === "string" ? [block.text] : [])).join("\n")
}

/** A harness item no renderer took: a displayed Pi `custom/*` message's text, nothing else. */
/** A background session that ended well stays out of the transcript, as in the Pi tab. */
function isSilentShellItem(item: HarnessItem): boolean {
  if (item.type !== "custom/interactive-shell-transfer" || !isRecord(item.payload)) return false
  return isSilentShellNotice({ role: "custom", customType: "interactive-shell-transfer", details: item.payload.details } as AgentMessage)
}

function unrenderedHarnessItem(item: HarnessItem, fileLinks: FileLinks): ReactNode {
  if (!item.type.startsWith("custom/") || !isRecord(item.payload) || item.payload.display === false) return null
  const text = customText(item.payload.content)
  return text ? <LaTeXMarkdown content={text} fileLinks={fileLinks} /> : null
}

const PreviewContext = createContext<(attachment: Attachment) => void>(() => {})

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
    case "assistant": return <LaTeXMarkdown key={item.itemId} content={item.text} streaming={live} fileLinks={fileLinks} />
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
    case "harness": return isSilentShellItem(item) ? null : <Fragment key={item.itemId}>{renderHarnessItem(item, () => unrenderedHarnessItem(item, fileLinks))}</Fragment>
    case "subagent": return <p key={item.itemId} className="my-1 text-xs text-ink-muted">{item.label}{item.status && ` · ${item.status}`}</p>
    case "notice": return <p key={item.itemId} className={item.level === "error" ? "my-1 text-xs text-danger" : "my-1 text-xs text-ink-muted"}>{item.text}</p>
    case "user": return null
  }
}

function processCounts(items: ThreadItem[]): { messageCount: number; toolCallCount: number } {
  const toolCallCount = items.filter((item) => item.kind === "toolCall").length
  return { messageCount: Math.max(1, items.length - toolCallCount), toolCallCount }
}

/** The answer: text stays visible, each run of activity folds into "Process details"; a live turn keeps its last run open. */
function ThreadAnswer({ items, context }: { items: ThreadItem[]; context: ItemContext }) {
  const rendered: ReactNode[] = []
  let activity: ThreadItem[] = []
  const flush = (isLast: boolean) => {
    const group = activity
    activity = []
    if (group.length === 0) return
    if (context.live && isLast) {
      rendered.push(...group.map((item) => renderItem(item, context)))
      return
    }
    rendered.push(
      <ProcessDetails key={`activity-${group[0].itemId}`} {...processCounts(group)}>
        {() => group.map((item) => renderItem(item, context))}
      </ProcessDetails>,
    )
  }
  for (const item of items) {
    if (isActivity(item)) {
      activity.push(item)
      continue
    }
    flush(false)
    rendered.push(renderItem(item, context))
  }
  flush(true)
  return <>{rendered}</>
}

function answerText(items: ThreadItem[]): string {
  return items.flatMap((item) => (item.kind === "assistant" ? [item.text] : [])).join("\n\n")
}

const ThreadTurnPreview = memo(function ThreadTurnPreview({ turn, fileLinks }: { turn: ThreadTurn; fileLinks: FileLinks }) {
  const process = turn.items.filter(isActivity)
  const text = answerText(turn.items)
  return (
    <TurnPreview tools={[]}>
      {process.length > 0 && <ProcessSummary {...processCounts(process)} />}
      {text && <LaTeXMarkdown content={previewHead(text, PREVIEW_HEAD_CHARS)} fileLinks={fileLinks} />}
    </TurnPreview>
  )
})

/** One open turn; memoized so a streamed delta re-renders the newest turn only. */
const ThreadTurnBody = memo(function ThreadTurnBody({ turn, streaming, fileLinks, openFile, onCollapse }: {
  turn: ThreadTurn
  /** The item the running turn still writes, for the newest turn only. */
  streaming: ThreadItem | null
  fileLinks: FileLinks
  openFile: (path: string, line?: number) => void
  onCollapse?: () => void
}) {
  const items = streaming ? [...turn.items, streaming] : turn.items
  const { prompt, live } = turn
  const context = { live, fileLinks, openFile }
  return (
    <>
      {prompt && (
        <TurnQuestion text={prompt.text} live={live} onCollapse={onCollapse}>
          <LaTeXMarkdown content={prompt.text} fileLinks={fileLinks} />
          {prompt.contextLabels.length > 0 && <p className="my-1 text-xs text-ink-faint">{prompt.contextLabels.join(" · ")}</p>}
          <ItemImages attachments={imageAttachments(prompt.images, "image")} />
        </TurnQuestion>
      )}
      {items.length > 0 && (
        <TurnSurface>
          <TurnAnswer text={answerText(items)} live={live} branchLabel="Branch session from this point" tail={isActivity(items[items.length - 1]) ? "activity" : "text"}>
            <ThreadAnswer items={items} context={context} />
          </TurnAnswer>
        </TurnSurface>
      )}
    </>
  )
})

function ThreadTranscript({ transcript, fileLinks, paddingBottom }: { transcript: Transcript; fileLinks: FileLinks; paddingBottom?: number }) {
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
  return (
    <PreviewContext.Provider value={setPreview}>
      <ConversationColumn
        turns={turns}
        renderPreview={(turn) => <ThreadTurnPreview turn={turn} fileLinks={fileLinks} />}
        renderBody={(turn, _index, collapse) => (
          <ThreadTurnBody turn={turn} streaming={turn === lastTurn ? streaming : null} fileLinks={fileLinks} openFile={openFile} onCollapse={collapse} />
        )}
        footer={<AttachmentPreview attachment={preview} onClose={() => setPreview(null)} />}
        paddingBottom={paddingBottom}
      />
    </PreviewContext.Provider>
  )
}

// ---- Header

/** A harness model as the Pi model controls name it: Pi's slug `<provider>/<id>` split at its first slash. */
function piModelOf(harness: Harness, model: Model): PiModel {
  const slash = model.id.indexOf("/")
  if (slash <= 0) return { provider: harness.id, id: model.id, name: model.label }
  return { provider: model.id.slice(0, slash), id: model.id.slice(slash + 1), name: model.label }
}

/** `model` of `harness` at `thinking`, clamped to the model's ladder; null for a model without reasoning. */
function modelRefFor(harness: Harness, model: Model, thinking: string | null): ModelRef {
  const levels = model.thinkingLevels
  return { harness: harness.id, model: model.id, thinking: levels.length === 0 ? null : clampThinking(thinking ?? "medium", levels) }
}

function usageStatsOf(contextUsage: ContextUsage | null): PiUsageStats | null {
  if (!contextUsage?.windowTokens) return null
  const { usedTokens, windowTokens } = contextUsage
  return { contextUsage: { tokens: usedTokens, contextWindow: windowTokens, percent: (usedTokens / windowTokens) * 100 } }
}

function toneOf(summary: ThreadSummary | null, isConnected: boolean): StatusTone {
  if (summary?.status === "failed") return "error"
  if (!summary || !isConnected) return "idle"
  return summary.status === "idle" ? "ready" : "active"
}

/** The header's model, thinking and harness controls over the thread's summary and the engine's harnesses. */
function useThreadHeader(summary: ThreadSummary | null, tone: StatusTone, contextUsage: ContextUsage | null, setModel: (model: ModelRef) => void): ThreadHeaderProps {
  const harnesses = useHarnesses()
  const harness = harnesses.find((candidate) => candidate.id === summary?.harness)
  const modelsByControl = useMemo(
    () => new Map((harness?.models ?? []).map((model) => [piModelOf(harness!, model), model])),
    [harness],
  )
  const current = harness?.models.find((model) => model.id === summary?.model.model)
  const thinking = summary?.model.thinking ?? null
  const selectableHarnesses = harnesses.filter((candidate) => candidate.available !== false && candidate.models.length > 0)
  return {
    summary,
    tone,
    controls: {
      model: [...modelsByControl].find(([, model]) => model === current)?.[0] ?? null,
      models: [...modelsByControl.keys()],
      thinkingLevel: thinking,
      thinkingLevels: current?.thinkingLevels ?? [],
      stats: usageStatsOf(contextUsage),
      onModel: (control) => {
        const model = modelsByControl.get(control)
        if (harness && model) setModel(modelRefFor(harness, model, thinking))
      },
      onThinking: (level) => {
        if (summary) setModel({ ...summary.model, thinking: level })
      },
    },
    harnessChoice: summary ? {
      harness: summary.harness,
      harnesses: selectableHarnesses.map(({ id, label }) => ({ id, label })),
      onHarness: (harnessId) => {
        const picked = selectableHarnesses.find((candidate) => candidate.id === harnessId)
        if (picked && picked.id !== summary.harness) setModel(modelRefFor(picked, picked.models[0], thinking))
      },
    } : undefined,
  }
}

// ---- Composer

const loadCommands = (threadId: string) => fetchThreadCommands(threadId)

function piCommandOf(command: ThreadCommand): PiCommand {
  const source = command.source === "prompt" || command.source === "skill" ? command.source : "extension"
  return { name: command.name, description: command.description, source }
}

/** The thread's commands for the composer's `/` completion, none until loaded or when the list fails. */
function useThreadCommands(threadId: string): PiCommand[] {
  const loaded = useLoaded(threadId, loadCommands).value
  return useMemo(() => (loaded ?? []).map(piCommandOf), [loaded])
}

/** `/name args` naming a listed command, as that command's call; null for any other text. */
function commandCallOf(text: string, commands: PiCommand[]): { name: string; args: string } | null {
  const match = /^\/(\S+)\s*([\s\S]*)$/.exec(text.trim())
  if (!match || !commands.some((command) => command.name === match[1])) return null
  return { name: match[1], args: match[2] }
}

/** How a send is delivered: a new turn while idle, else steered into the running one or queued after it (Alt+Enter). */
function sendModeOf(composerMode: PiSubmit["mode"], isRunning: boolean): SendMode {
  if (!isRunning) return "prompt"
  return composerMode === "followUp" ? "followUp" : "steer"
}

/**
 * One agent thread docked in a side panel: its header (`renderHeader`), transcript and composer, with its open secret requests.
 *
 * - `insertion` goes into the composer once it is enabled (a quote, a canvas screenshot), `onInserted` follows
 * - `lead` leads the next prompt once (a PDF chat's `Text: <path>`, a moved file's new path), `onLeadSent` follows. Commands never carry it
 * - A refused or failed send keeps the draft and shows why with the composer's notices
 */
/** The composer's dialog for an open extension dialog; secret requests show as cards instead. */
function composerDialog(dialog: Dialog | null): ExtensionDialog | undefined {
  if (dialog?.type !== "extension") return undefined
  const { request } = dialog
  const id = request.requestId
  if (request.kind === "select") return { id, method: "select", title: request.title, options: request.options }
  if (request.kind === "confirm") return { id, method: "confirm", title: request.title, message: request.message ?? undefined }
  if (request.multiline) return { id, method: "editor", title: request.title, prefill: request.prefill ?? undefined }
  return { id, method: "input", title: request.title, placeholder: request.placeholder ?? undefined }
}

export function ThreadView({ threadId, cwd, renderHeader, insertion, onInserted, lead, onLeadSent }: {
  threadId: string
  cwd: string
  renderHeader?: (header: ThreadHeaderProps) => ReactNode
  insertion?: PiInsertion | null
  onInserted?: () => void
  lead?: string
  onLeadSent?: () => void
}) {
  const openFile = useOpenFile()
  const fileLinks = useMemo<FileLinks>(() => ({ base: cwd, open: openFile }), [cwd, openFile])
  const { summary, transcript, contextUsage, isLoaded, connection, error, actions } = useThread(threadId)
  const secrets = useThreadSecrets(threadId)
  const commands = useThreadCommands(threadId)
  const [notice, setNotice] = useState<Notice | null>(null)
  const isRunning = transcript.status === "running"
  const dock = useComposerDock(false)
  const { mountColumn } = dock

  const showError = useCallback((reason: unknown) => setNotice({ id: String(Date.now()), text: messageOf(reason), tone: "error" }), [])
  const setModel = (model: ModelRef) => void actions.setModel(model).catch(showError)
  const header = useThreadHeader(summary, toneOf(summary, connection.kind === "open"), contextUsage, setModel)

  // The lead already sent: one the owner has not cleared yet never leads a second prompt
  const sentLead = useRef<string | null>(null)
  useEffect(() => {
    if (!lead) sentLead.current = null
  }, [lead])

  const submit = async ({ action, images, mode }: PiSubmit): Promise<boolean> => {
    setNotice(null)
    if (action.kind === "bash") {
      setNotice({ id: "shell", text: SHELL_REFUSAL, tone: "warning" })
      return false
    }
    try {
      if (action.kind === "compact") {
        await actions.command("compact", action.instructions ?? "")
        return true
      }
      const commandCall = commandCallOf(action.text, commands)
      if (commandCall) {
        await actions.command(commandCall.name, commandCall.args)
        return true
      }
      const isLeadOwed = lead !== sentLead.current
      const text = withLead(action.text, isLeadOwed ? lead : undefined)
      const outgoing = images.map(({ mimeType, data }) => ({ mimeType, data }))
      await actions.send(text, outgoing, sendModeOf(mode, isRunning))
      if (text !== action.text) {
        sentLead.current = lead ?? null
        onLeadSent?.()
      }
      return true
    } catch (reason) {
      showError(reason)
      return false
    }
  }

  const interrupt = async () => {
    await actions.interrupt().catch(showError)
    return []
  }

  const connectionNotice: Notice | null = connection.kind === "closed" ? { id: "closed", text: connection.reason, tone: "error" } : null
  const readNotice: Notice | null = error ? { id: "read", text: error, tone: "error" } : null
  const notices = [connectionNotice, readNotice, notice].filter((shown): shown is Notice => shown !== null)
  const secretCards = secrets.requests.map((request) => (
    <SecretRequestCard
      key={request.requestId}
      request={request}
      onAnswer={(reference) => secrets.answer(request.requestId, reference)}
      onDecline={() => secrets.decline(request.requestId)}
    />
  ))

  return (
    <div className="flex min-h-0 min-w-0 flex-1">
      <section ref={mountColumn} className="relative flex min-h-0 min-w-0 flex-1 flex-col">
        {renderHeader?.(header)}
        <ThreadTranscript transcript={transcript} fileLinks={fileLinks} paddingBottom={dock.paddingBottom} />
        <ComposerDock dock={dock}>
          <PiComposer
            sessionKey={threadId}
            files={{ cwd }}
            running={isRunning}
            disabled={!isLoaded}
            commands={commands}
            dialog={composerDialog(transcript.dialog)}
            queue={EMPTY_QUEUE}
            notices={notices}
            statusLines={NO_STATUS_LINES}
            editorText={null}
            roster={secretCards.length > 0 ? <div className="pointer-events-auto mx-auto mb-2 flex w-full max-w-2xl flex-col gap-2">{secretCards}</div> : undefined}
            insertion={insertion}
            onInserted={onInserted}
            onSubmit={submit}
            onAbort={interrupt}
            onAnswerDialog={(dialogId, answer) => void actions.answerDialog(dialogId, answer).catch(showError)}
          />
        </ComposerDock>
      </section>
    </div>
  )
}
