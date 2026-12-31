// One agent thread on any harness: its header, transcript and composer.
// - `docked` keeps the composer at the bottom, for a side panel; `tab` lifts it under a greeting while the thread is empty
// - A streamed delta re-renders only the transcript, and nothing while the tab is hidden: `ThreadView` itself must not hold the items
// - A switch of tabs renders nothing of it but the few small parts that depend on being in front
"use client"

import dynamic from "next/dynamic"
import { useCallback, useEffect, useEffectEvent, useMemo, useRef, useState, type ComponentProps, type ReactNode } from "react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import type { OutgoingText } from "@/hooks/useOutgoing"
import { Passages } from "@/components/content/passages/Passages"
import type { StatusTone } from "@/components/ui/StatusDot"
import { useMarkTabActivity, useReadTabActive, useTabActive, useTabShown } from "@/contexts/TabContext"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { ComposerDock, useComposerDock } from "@/features/conversation/ComposerDock"
import type { SendOutcome } from "@/features/conversation/composer/ChatInput"
import { useComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { useConversationRecording, useSendWatch, type SendWatch } from "@/features/conversation/useConversationRecording"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { enterFromOverview } from "./factory/snapFactoryView"
import { leaveOverview, shownOverviews } from "./session-page/shownOverviews"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { useOverviewOnEntry } from "./session-page/useOverviewOnEntry"
import { piDraftKey } from "./composerInput"
import { forkOf, ThreadAsk } from "./ThreadAsk"
import { REPLY, readAnswerPassage } from "@/features/conversation/answerPassage"
import { useOpenFile } from "@/features/editor/FilePanel"
import {
  type LiveThreadState, type LiveNotice, type ContextUsage, type Dialog, type Harness, type ModelRef,
  type NoticeAction, type OutgoingImage, type TakenBackMessage, type ThreadCommand, type ThreadSummary, briefingsResource, liveThread,
  type PiFileScope, type ThreadItem,
} from "@/lib/client"
import { firstNamedModel, INHERITED_MODEL, isTurnInProgress, modelRefFor, selectableHarnesses, sessionSkillText, SKILL_CALL } from "@/lib/domain/threads"
import { useStore } from "@/hooks/useStore"
import { cn } from "@/lib/utils"
import { cancelInteraction, interactionPainted, startInteraction } from "@/lib/perf"
import { owedLeads, sendModeOf, withLead } from "@/lib/workbenchLead"
import { typedPrompt } from "@/features/threads/skillText"
import { SecretRequestCard } from "@/features/threads/SecretRequestCard"
import { useHarnesses } from "@/features/threads/threadLists"
import { useThreadActions, useThreadSelector, useWholeTranscript } from "@/features/threads/useThread"
import { useThreadCommands } from "@/features/threads/useThreadCommands"
import { PendingMessages } from "@/features/threads/PendingMessages"
import { compactAfterTurn, useFailedCompaction, useThreadFollowUps } from "@/features/threads/useThreadFollowUps"
import { useThreadSecrets } from "@/features/threads/useThreadSecrets"
import { isBtwCommand, parseSideQuestion } from "./btw"
import type { ContextBreakdown } from "./contextUsage"
import { useLiveOpenFileRequests } from "./openFile"
import { imageRefusal, PiComposer, returnedMessage, takenBackMessage, type Notice, type PiInsertion, type PiSubmit } from "./PiComposer"
import { piModelOf } from "./piModels"
import type { HarnessChoice, PiModelControls, PiPanelHeader, PiUsageStats } from "./PiTopBar"
import { ThreadTranscript, type ThreadTranscriptSearch, type ThreadTurnActions } from "./ThreadTranscript"
import type { ExtensionDialog, PiCommand } from "./types"
import { describeError } from "@/lib/utils"

/** `summary` is null until the thread is first read. */
export type ThreadHeaderProps = PiPanelHeader & { summary: ThreadSummary | null }

const SHELL_REFUSAL = "Shell commands (!) are not available in this chat"
const OFFLINE_NOTICE = "Disconnected, retrying"

/** `choice` offering no other harness: the engine refuses to move a started thread to another one. */
export function fixedHarness(choice: HarnessChoice): HarnessChoice {
  return { ...choice, harnesses: choice.harnesses.filter(({ id }) => id === choice.harness) }
}

/**
 * Model, thinking and harness controls that show `current`; null: nothing picked yet.
 *
 * A model pick keeps the thinking level where the new model offers it; a harness pick starts on that harness's first model.
 */
export function threadModelControls(
  harnesses: Harness[], current: ModelRef | null, onChange: (model: ModelRef) => void,
): { controls: PiModelControls; harnessChoice?: HarnessChoice } {
  const harness = harnesses.find((candidate) => candidate.id === current?.harness)
  const listed = (harness?.models ?? []).filter((model) => model.id !== INHERITED_MODEL || model.id === current?.model)
  const choices = listed.map((model) => ({ control: piModelOf(harness!, model), model }))
  const currentChoice = choices.find(({ model }) => model.id === current?.model)
  const thinking = current?.thinking ?? null
  const selectable = selectableHarnesses(harnesses)
  const controls: PiModelControls = {
    model: currentChoice?.control ?? null,
    models: choices.map(({ control }) => control),
    thinkingLevel: thinking,
    thinkingLevels: currentChoice?.model.thinkingLevels ?? [],
    onModel: (control) => {
      // By name, as a dropdown may hand back a control of an earlier render
      const picked = choices.find((choice) => choice.control.provider === control.provider && choice.control.id === control.id)
      if (harness && picked) onChange(modelRefFor(harness, picked.model, thinking))
    },
    onThinking: (level) => {
      if (current) onChange({ ...current, thinking: level })
    },
  }
  if (!current) return { controls }
  const harnessChoice: HarnessChoice = {
    harness: current.harness,
    harnesses: selectable.map(({ id, label }) => ({ id, label })),
    onHarness: (harnessId) => {
      const picked = selectable.find((candidate) => candidate.id === harnessId)
      const model = picked ? firstNamedModel(picked) : undefined
      if (picked && model && picked.id !== current.harness) onChange(modelRefFor(picked, model, thinking))
    },
  }
  return { controls, harnessChoice }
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

function piCommandOf(command: ThreadCommand): PiCommand {
  const source = command.source === "prompt" || command.source === "skill" ? command.source : "extension"
  return { name: command.name, description: command.description, source }
}

/** `text` as the call of a listed command (`/name args`) or of a skill the session offers (`$name args`), null for any other text. */
function commandCallOf(text: string, commands: PiCommand[]): { name: string; args: string; source: PiCommand["source"] } | null {
  const match = /^([/$])(\S+)\s*([\s\S]*)$/.exec(text.trim())
  const called = match && (match[1] === "$" ? `skill:${match[2]}` : match[2])
  const command = commands.find(({ name }) => name === called)
  if (!match || !command) return null
  return { name: command.name, args: match[3], source: command.source }
}

function composerNotice(notice: LiveNotice, runCommand: (name: string, args: string) => void): Notice {
  const { id, level, text, action } = notice
  if (!action) return { id, text, tone: level }
  return { id, text, tone: level, action: { label: action.label, run: () => runNoticeAction(action, runCommand) } }
}

function runNoticeAction(action: NoticeAction, runCommand: (name: string, args: string) => void) {
  if (action.kind === "command") runCommand(action.name, action.args ?? "")
  else window.open(action.url, "_blank", "noopener,noreferrer")
}

function composerDialog(dialog: Dialog | null): ExtensionDialog | undefined {
  if (!dialog) return undefined
  const { request } = dialog
  const id = request.requestId
  if (request.kind === "select") return { id, method: "select", title: request.title, options: request.options }
  if (request.kind === "confirm") return { id, method: "confirm", title: request.title, message: request.message ?? undefined }
  if (request.multiline) return { id, method: "editor", title: request.title, prefill: request.prefill ?? undefined }
  return { id, method: "input", title: request.title, placeholder: request.placeholder ?? undefined }
}

// Each selector answers a field or a primitive, so the view re-renders only when it changes
const selectSummary = (state: LiveThreadState) => state.summary
const selectStatus = (state: LiveThreadState) => state.thread.transcript.status
const selectDialog = (state: LiveThreadState) => state.thread.transcript.dialog
const selectContextUsage = (state: LiveThreadState) => state.thread.contextUsage
const selectIsLoaded = (state: LiveThreadState) => state.isLoaded
const selectConnection = (state: LiveThreadState) => state.connection
const selectError = (state: LiveThreadState) => state.error
const selectTranscript = (state: LiveThreadState) => state.thread.transcript
const selectIsLive = ({ thread: { transcript } }: LiveThreadState) => transcript.status === "running" || transcript.streaming !== null
const selectStatusLines = (state: LiveThreadState) => state.thread.statusLines
const selectLiveNotices = (state: LiveThreadState) => state.notices
const selectIsEmpty = ({ isLoaded, thread: { transcript } }: LiveThreadState) =>
  isLoaded && transcript.items.length === 0 && transcript.streaming === null

/** The first load brought the newest messages; a later reload keeps them on display. */
const selectIsShown = ({ isLoaded, revision }: LiveThreadState) => isLoaded || revision > 0
const selectIsWhole = ({ isLoaded, thread }: LiveThreadState) => isLoaded && thread.earlier === null
const selectIsStreaming = (state: LiveThreadState) => state.thread.transcript.streaming !== null
const selectMessageCount = ({ thread: { transcript } }: LiveThreadState) =>
  transcript.items.filter(({ kind }) => kind === "user" || kind === "assistant").length
const selectQuestion = ({ thread: { transcript } }: LiveThreadState) =>
  transcript.items.findLast(({ kind }) => kind === "user")?.itemId ?? null
const selectOwnMessage = (state: LiveThreadState) => state.thread.pending.at(-1)?.id ?? selectQuestion(state)

function isModelOutput(item: ThreadItem): boolean {
  if (item.kind === "assistant" || item.kind === "reasoning") return item.text.trim() !== ""
  return item.kind === "toolCall"
}

/** Whether the model answered anything after the newest question. */
function selectHasOutput({ thread: { transcript: { items, streaming } } }: LiveThreadState): boolean {
  if (streaming && isModelOutput(streaming)) return true
  const latest = items.findLast((item) => item.kind === "user" || isModelOutput(item))
  return latest !== undefined && latest.kind !== "user"
}

/** Records for the performance measurements when the thread's content is painted. Draws nothing. */
function ThreadRecording({ threadId, sendWatch }: { threadId: string; sendWatch: SendWatch }) {
  const isInFront = useTabActive()
  const isShown = useThreadSelector(threadId, selectIsShown)
  const isWhole = useThreadSelector(threadId, selectIsWhole)
  const hasFailed = useThreadSelector(threadId, selectError) !== null
  const messageCount = useThreadSelector(threadId, selectMessageCount)
  useConversationRecording(sendWatch, {
    surface: "session",
    messageCount: isShown ? messageCount : undefined,
    isStreaming: useThreadSelector(threadId, selectIsStreaming),
    isTurnRunning: isTurnInProgress(useThreadSelector(threadId, selectStatus)),
    ownMessage: useThreadSelector(threadId, selectOwnMessage),
    question: useThreadSelector(threadId, selectQuestion),
    hasOutput: useThreadSelector(threadId, selectHasOutput),
  })

  useEffect(() => {
    if (!isInFront || !isShown) return
    const target = { key: threadId, count: messageCount }
    interactionPainted("return_session", "shown", target)
    interactionPainted("open_session", "first", target)
    if (isWhole) interactionPainted("open_session", "complete", target)
  }, [isInFront, isShown, isWhole, threadId, messageCount])

  useEffect(() => {
    if (!isInFront || !hasFailed || isWhole) return
    cancelInteraction("open_session")
    if (isShown) return
    // A thread just created: its first message waits for the load
    cancelInteraction("new_session")
    cancelInteraction("send")
  }, [isInFront, hasFailed, isWhole, isShown])
  return null
}

/** Shows and leaves the overview. A component of its own, as it follows the tab in front: a switch of tabs must not render the view. */
function OverviewOnEntry({ threadId, isSearching }: { threadId: string; isSearching: boolean }) {
  useOverviewOnEntry(threadId, isSearching)
  return null
}

/** Follows the live transcript. While the thread runs in a tab that is not shown, it stands still. */
function LiveThreadTranscript({ threadId, ...props }: { threadId: string } & Omit<ComponentProps<typeof ThreadTranscript>, "transcript">) {
  const isLive = useThreadSelector(threadId, selectIsLive)
  const isShown = useTabShown()
  const isPaused = !isShown && isLive
  const heldTranscript = useMemo(() => isPaused ? selectTranscript(liveThread(threadId).store.get()) : null, [threadId, isPaused])
  const transcript = useThreadSelector(threadId, (state) => heldTranscript ?? selectTranscript(state))
  const hasEarlier = useWholeTranscript(threadId, isShown)
  const loadEarlier = useCallback(() => { void liveThread(threadId).loadEarlier() }, [threadId])
  return <ThreadTranscript transcript={transcript} onLoadEarlier={hasEarlier ? loadEarlier : undefined} {...props} />
}

const LazySessionOverview = dynamic(() => import("./session-page/SessionOverview").then((m) => ({ default: m.SessionOverview })), { ssr: false })

export interface ThreadViewProps {
  threadId: string
  cwd: string
  /** Whose files `@` completes; the thread's folder by default. */
  files?: PiFileScope
  layout?: "docked" | "tab"
  renderHeader?: (header: ThreadHeaderProps) => ReactNode
  /** Before the composer's controls, after its "+" menu. */
  composerLeading?: (header: ThreadHeaderProps) => ReactNode
  /** Where the decisions of the thread's briefing find the factory records they name; its folder's by default. */
  brainstormRef?: BrainstormRef
  /** Before the composer's dictation button. */
  composerTrailing?: (header: ThreadHeaderProps) => ReactNode
  /** Goes into the composer once it is enabled. */
  insertion?: PiInsertion | null
  onInserted?: () => void
  /** Opens the next prompt once, never a command (a PDF chat's `Text: <path>`). */
  lead?: string
  onLeadSent?: () => void
  /** The first message of a new thread, submitted once the thread is read; a failed one goes into the composer. */
  firstSubmit?: PiSubmit | null
  onFirstSubmitted?: () => void
  outgoing?: OutgoingText | null
  /** Runs a `!` command (`context` true: its output goes with the next message) or a `!!` one; absent, both are refused. */
  onShell?: (command: string, context: boolean) => Promise<void>
  /** Takes a `/btw` side question and its images instead of the thread; rejects when it was not delivered. */
  onSideQuestion?: (text: string, images: OutgoingImage[]) => Promise<void>
  turnActions?: ThreadTurnActions
  search?: ThreadTranscriptSearch
  contextBreakdown?: ContextBreakdown | null
  /** Panels beside the thread's column. */
  aside?: ReactNode
}

/**
 * One agent thread with its header, transcript, composer and open secret requests. A refused or failed send keeps the draft
 * and shows why above the composer.
 */
export function ThreadView({
  threadId, cwd, files, layout = "docked", renderHeader, composerLeading, brainstormRef, composerTrailing, insertion, onInserted, lead: ownLead, onLeadSent,
  firstSubmit = null, onFirstSubmitted, outgoing = null, onShell, onSideQuestion, turnActions, search,
  contextBreakdown, aside,
}: ThreadViewProps) {
  const openFile = useOpenFile()
  const fileLinks = useMemo<FileLinks>(() => ({ base: cwd, open: openFile }), [cwd, openFile])
  useLiveOpenFileRequests(threadId, openFile)
  const summary = useThreadSelector(threadId, selectSummary)
  const status = useThreadSelector(threadId, selectStatus)
  const dialog = useThreadSelector(threadId, selectDialog)
  const contextUsage = useThreadSelector(threadId, selectContextUsage)
  const isLoaded = useThreadSelector(threadId, selectIsLoaded)
  const connection = useThreadSelector(threadId, selectConnection)
  const error = useThreadSelector(threadId, selectError)
  const statusLines = useThreadSelector(threadId, selectStatusLines)
  const liveNotices = useThreadSelector(threadId, selectLiveNotices)
  const isEmpty = useThreadSelector(threadId, selectIsEmpty)
  const actions = useThreadActions(threadId)
  const followUps = useThreadFollowUps(threadId)
  const readIsTabActive = useReadTabActive()
  const sendWatch = useSendWatch()
  const isMessageHeld = followUps.waiting !== null
  useEffect(() => {
    if (isMessageHeld) sendWatch.end()
  }, [isMessageHeld, sendWatch])
  const harnesses = useHarnesses()
  const secrets = useThreadSecrets(threadId)
  const { commands: threadCommands, isLoading: areCommandsLoading, requestCommands, awaitCommands } = useThreadCommands(threadId)
  const commands = useMemo(() => threadCommands.map(piCommandOf), [threadCommands])
  const [notice, setNotice] = useState<Notice | null>(null)
  const [returned, setReturned] = useState<PiInsertion | null>(null)
  const [column, setColumn] = useState<HTMLDivElement | null>(null)
  const isRunning = isTurnInProgress(status)
  const markActivity = useMarkTabActivity()
  const wasRunning = useRef(isRunning)
  useEffect(() => {
    if (wasRunning.current && !isRunning) markActivity()
    wasRunning.current = isRunning
  }, [isRunning, markActivity])
  const composerRef = useRef<ChatInputHandle>(null)
  const isOverview = useStore(shownOverviews, (shown) => shown[threadId] === true)
  const briefingRef = useMemo(() => brainstormRef ?? { repo: cwd, store: cwd }, [brainstormRef, cwd])
  const dock = useComposerDock(layout === "tab" && isEmpty && !firstSubmit && !isOverview)
  const { mountColumn } = dock

  const showError = useCallback((reason: unknown) => setNotice({ id: String(Date.now()), text: describeError(reason), tone: "error" }), [])
  const setModel = (model: ModelRef) => void actions.setModel(model).catch(showError)
  const answerDialog: ComponentProps<typeof PiComposer>["onAnswerDialog"] = (dialogId, answer) =>
    void actions.answerDialog(dialogId, answer).catch(showError)
  // A select or confirm dialog takes Escape in the composer's picker; a text dialog needs this layer, else Escape stops the turn
  useEscapeLayer(() => {
    if (dialog) answerDialog(dialog.request.requestId, { cancelled: true })
  }, dialog?.request.kind === "input")
  const { controls, harnessChoice } = threadModelControls(harnesses, summary?.model ?? null, setModel)
  const header: ThreadHeaderProps = {
    threadId,
    summary,
    tone: toneOf(summary, connection === "open"),
    controls: { ...controls, stats: usageStatsOf(contextUsage), context: contextBreakdown, harnessSessionId: summary?.harnessSessionId },
    harnessChoice: harnessChoice && fixedHarness(harnessChoice),
  }

  // A document attached to this thread may owe it a lead too, e.g. a moved file's new path
  const owed = useStore(owedLeads, (leads) => leads.find((other) => other.threadId === threadId))
  const lead = ownLead ?? owed?.lead
  const leadSent = ownLead === undefined ? owed?.onSent : onLeadSent
  // The owner may clear a sent lead late: it must not open a second prompt
  const sentLead = useRef<string | null>(null)
  useEffect(() => {
    if (!lead) sentLead.current = null
  }, [lead])

  const [compactionFailure, forgetCompactionFailure] = useFailedCompaction(threadId)

  // A failed edit gives its text back to the composer unless the user has typed a draft meanwhile
  const [, setDraft] = useComposerDraft(piDraftKey(threadId))
  const reportingTurnActions = useMemo<ThreadTurnActions | undefined>(() => {
    if (!turnActions) return undefined
    const { onRemoveFrom, onEdit } = turnActions
    return {
      onRemoveFrom: onRemoveFrom && ((prompt) => void Promise.resolve(onRemoveFrom(prompt)).catch(showError)),
      onEdit: onEdit && ((prompt, text) => void Promise.resolve(onEdit(prompt, text)).catch((reason) => {
        showError(reason)
        setDraft((current) => current || typedPrompt(text))
      })),
    }
  }, [turnActions, showError, setDraft])

  const runShell = async (command: string, context: boolean): Promise<SendOutcome> => {
    if (!onShell) {
      setNotice({ id: "shell", text: SHELL_REFUSAL, tone: "warning" })
      return "refused"
    }
    await onShell(command, context)
    return "sent"
  }

  const refuseImages = (what: string): SendOutcome => {
    sendWatch.end()
    setNotice({ id: "images", text: imageRefusal(what), tone: "warning" })
    return "refused"
  }

  /** Sends `fullText` as a message, or without the waiting comments as the command it calls. */
  const sendPrompt = async (fullText: string, images: OutgoingImage[], mode: PiSubmit["mode"], textWithoutComments = fullText): Promise<SendOutcome> => {
    const hasImages = images.length > 0
    const isCall = fullText.trim().startsWith("/") || SKILL_CALL.test(fullText)
    // Without images an unreadable list leaves the text a message; with them it could name an extension command, which takes none
    const readCommands = !isCall ? [] : await awaitCommands().catch((reason: unknown) => {
      if (hasImages) throw reason
      return []
    })
    const listed = readCommands.map(piCommandOf)
    const called = commandCallOf(fullText, listed)
    const isCommand = called !== null && called.source !== "skill"
    const text = isCommand ? textWithoutComments : fullText
    const commandCall = isCommand ? commandCallOf(text, listed) : called
    const sent = text === fullText ? "sent" : "sentWithoutComments"
    if (commandCall && !hasImages) {
      if (commandCall.source === "extension") sendWatch.end()
      await actions.command(commandCall.name, commandCall.args)
      return sent
    }
    if (commandCall?.source === "extension") return refuseImages(`/${commandCall.name}`)
    // A led command would no longer open the message, and so not be expanded
    const isLeadOwed = !commandCall && lead !== sentLead.current
    const ledText = withLead(text, isLeadOwed ? lead : undefined)
    // The session's own skill is unknown to the library: Pi expands it by its full name. Its line breaks stay, since a decision's answer needs its own line
    const sentText = commandCall?.source === "skill" ? sessionSkillText(text, listed).trim() : ledText
    await followUps.send(sentText, images, sendModeOf(mode, isRunning))
    void briefingsResource.load().catch(() => {})
    if (ledText !== text) {
      sentLead.current = lead ?? null
      leadSent?.()
    }
    return sent
  }

  const submit = async ({ action, images, mode, textWithoutComments }: PiSubmit): Promise<SendOutcome> => {
    setNotice(null)
    forgetCompactionFailure()
    markActivity()
    leaveOverview(threadId)
    // A message into a running turn is not measured as a send and must not end the wait for an earlier one
    const isSend = action.kind === "prompt" && !isRunning
    if (isSend) sendWatch.start()
    try {
      if (action.kind === "bash") return await runShell(action.command, !action.excludeFromContext)
      if (action.kind === "compact") {
        if (mode === "followUp" && isRunning) compactAfterTurn(threadId, action.instructions ?? "")
        else await actions.command("compact", action.instructions ?? "")
        return "sent"
      }
      const outgoing = images.map(({ mimeType, data }) => ({ mimeType, data }))
      if (onSideQuestion && isBtwCommand(action.text)) {
        const question = textWithoutComments ?? action.text
        if (outgoing.length > 0 && parseSideQuestion(question) === null) return refuseImages("/btw without a question")
        sendWatch.end()
        await onSideQuestion(question, outgoing)
        return question === action.text ? "sent" : "sentWithoutComments"
      }
      return await sendPrompt(action.text, outgoing, mode, textWithoutComments)
    } catch (reason) {
      if (isSend) sendWatch.end()
      showError(reason)
      return "refused"
    }
  }

  const submitFirst = useEffectEvent(async (first: PiSubmit) => {
    if (readIsTabActive()) interactionPainted("new_session", "ready")
    else {
      cancelInteraction("new_session")
      cancelInteraction("send")
    }
    const submission = submit(first)
    // Before the submission settles: a view mounted again meanwhile must not send it twice
    onFirstSubmitted?.()
    if (await submission !== "refused") return
    setReturned(returnedMessage(first.action, first.images.map(({ attachment }) => attachment)))
  })
  const isFirstSent = useRef(false)
  useEffect(() => {
    if (!firstSubmit || isFirstSent.current || !isLoaded) return
    isFirstSent.current = true
    void submitFirst(firstSubmit)
  }, [firstSubmit, isLoaded])

  const submitOutgoing = useEffectEvent(async ({ take }: OutgoingText) => {
    const message = take()
    if (!message) return
    if (!isRunning) startInteraction("send")
    message.settle(await submit({ action: { kind: "prompt", text: message.text }, images: [], mode: "steer" }) !== "refused")
  })
  useEffect(() => {
    if (!outgoing || !isLoaded) return
    const soon = window.setTimeout(() => void submitOutgoing(outgoing))
    return () => window.clearTimeout(soon)
  }, [outgoing, isLoaded])

  /** Puts all `messages` into the composer at once: it holds one insertion, a second would replace the first. */
  const editTakenBack = (messages: TakenBackMessage[]) => {
    if (messages.length === 0) return
    sendWatch.end()
    const text = messages.map((message) => typedPrompt(message.text)).filter(Boolean).join("\n\n")
    setReturned(takenBackMessage(text, messages.flatMap(({ images }) => images)))
  }

  /** Stops the turn. Answers no texts for the draft: what comes back goes in with its images. */
  const interrupt = async (): Promise<string[]> => {
    const { returned: messages, error: failure } = await actions.interrupt()
    if (failure !== null) showError(failure)
    editTakenBack([...messages, ...followUps.takeBack()])
    return []
  }

  const connectionNotice: Notice | null = connection === "offline" ? { id: "closed", text: OFFLINE_NOTICE, tone: "error" } : null
  const readNotice: Notice | null = error ? { id: "read", text: error, tone: "error" } : null
  const secretsNotice: Notice | null = secrets.error ? { id: "secrets", text: secrets.error, tone: "error" } : null
  const waitingNotice: Notice | null = followUps.waiting
    ? { id: "waiting", text: followUps.waiting, tone: "info", action: { label: "Take back", run: () => editTakenBack(followUps.takeBack()), disabled: followUps.isSending } }
    : null
  const compactionNotice: Notice | null = compactionFailure === undefined ? null : { id: "compaction", text: describeError(compactionFailure), tone: "error" }
  const viewNotices = [connectionNotice, readNotice, secretsNotice, waitingNotice, compactionNotice, notice]
    .filter((shown): shown is Notice => shown !== null)
  const runNoticeCommand = (name: string, args: string) => void actions.command(name, args).catch(showError)
  const notices = [...viewNotices, ...liveNotices.map((live) => composerNotice(live, runNoticeCommand))]
  const secretCards = secrets.requests.map((request) => (
    <SecretRequestCard
      key={request.requestId}
      request={request}
      onAnswer={(reference) => secrets.answer(request.requestId, reference)}
      onApprove={(approval) => secrets.approve(request.requestId, approval)}
      onDecline={() => secrets.decline(request.requestId)}
    />
  ))
  const secretRequests = secretCards.length > 0
    ? <div className="pointer-events-auto mx-auto mb-2 flex w-full max-w-2xl flex-col gap-2">{secretCards}</div>
    : undefined

  return (
    <div className="flex min-h-0 min-w-0 flex-1">
      <section ref={mountColumn} className="relative flex min-h-0 min-w-0 flex-1 flex-col">
        {renderHeader?.(header)}
        <ThreadRecording threadId={threadId} sendWatch={sendWatch} />
        <OverviewOnEntry threadId={threadId} isSearching={search?.header !== undefined} />
        {/* Stays mounted below the overview, so the chat is there at once and where it was left */}
        <div className="relative flex min-h-0 min-w-0 flex-1 flex-col">
          <div className={cn("contents", isOverview && "invisible")} inert={isOverview}>
            <LiveThreadTranscript
              threadId={threadId}
              fileLinks={fileLinks}
              paddingBottom={dock.paddingBottom}
              onColumnChange={setColumn}
              turnActions={reportingTurnActions}
              search={search}
              interactive
            />
          </div>
          {isOverview && <LazySessionOverview threadId={threadId} brainstormRef={briefingRef} column={column} paddingBottom={dock.paddingBottom} focusComposer={() => composerRef.current?.focus()} />}
        </div>
        {column && (
          <Passages
            key={threadId}
            root={column}
            recipient={piDraftKey(threadId)}
            read={readAnswerPassage}
            documentKey={REPLY.key}
            isPartial
            isShown={!isOverview}
            renderAsk={(ask) => <ThreadAsk {...ask} open={forkOf(() => Promise.resolve(threadId))} />}
          />
        )}
        <ComposerDock dock={dock}>
          <PiComposer
            inputRef={composerRef}
            sessionKey={threadId}
            files={files ?? { cwd }}
            running={isRunning}
            disabled={!isLoaded}
            commands={commands}
            areCommandsLoading={areCommandsLoading}
            onType={requestCommands}
            dialog={composerDialog(dialog)}
            pending={<PendingMessages threadId={threadId} held={followUps.texts} onEdit={(message) => editTakenBack([message])} />}
            notices={notices}
            statusLines={statusLines}
            secretRequests={secretRequests}
            insertion={returned ?? insertion}
            onInserted={returned ? () => setReturned(null) : onInserted}
            leading={composerLeading?.(header)}
            trailing={composerTrailing?.(header)}
            onSubmit={submit}
            onEmptyEnter={isOverview ? () => enterFromOverview(threadId) : undefined}
            onAbort={interrupt}
            onAnswerDialog={answerDialog}
          />
        </ComposerDock>
      </section>
      {aside}
    </div>
  )
}
