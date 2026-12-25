// The thread view (contracts thread-view, thread-view-docked, pi-tab-threads): one agent thread on any harness, read through
// `features/threads` and drawn with the Pi tab's components (`ThreadTranscript`, `PiComposer`). Docked in a side panel (a workbench
// chat) or filling a Pi tab (`layout="tab"`: an empty thread lifts the composer under the greeting, like a chat).
// - Re-render scope: the view reads its chrome (summary, status, dialog, usage) through `useThreadSelector`, only the transcript child
//   reads the items, so a streamed delta re-renders neither the header nor the composer, and nothing at all in a tab that is not shown
// - Model and thinking reach the header (`renderHeader`) as Pi model controls (`threadModelControls`): a Pi model's slug is
//   `<provider>/<id>`, which the catalog dropdown names it by; a model of another harness has no catalog entry and shows in no dropdown
// - The composer: a listed `/command` runs as a harness command, `/compact` as Pi's (Alt+Enter while running: after the turn).
//   Images go as base64 (`OutgoingImage`). A command call has no place for them: with images a prompt or skill command is sent as
//   a message, which Pi expands too, any other command is refused; both are decided on the read command list
// - The command list is read at the first typed edit, not on showing the thread; a sent `/` text waits for it
// - A first message (`firstSubmit`) that fails goes into this thread's composer, text and images
// - Later parts plug into optional props, each absent until built: `onShell` (`!`/`!!`; absent: refused with a notice),
//   `onSideQuestion` (/btw), `followUps` (held follow-ups), `turnActions` (fork, edit), `search`, `contextBreakdown`,
//   `composerRoster` (subagents), `aside` (factory and btw panels)
// - A passage selected in an answer can be asked about (`/btw`) or commented on (a composer chip), through `PassageComments`
// - A Pi `/files` pick arriving live opens in the tab's file panel (`openFile.tsx`)
// - The composer shows the thread's live state on every harness: its status lines (`agent-proc` stays `PiComposer`'s inline
//   running control), its live notices after the view's own (an action runs a harness command or opens a link), and the
//   messages the agent has not read yet (`PendingMessages`). `editorText` stays null: no harness-neutral source
// - Data only through `features/threads`, except the command list (`fetchThreadCommands`), for which it has no hook yet
"use client"

import { useCallback, useEffect, useEffectEvent, useMemo, useRef, useState, type ComponentProps, type ReactNode } from "react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { PassageComments, passageMessage } from "@/components/content/PassageComments"
import type { StatusTone } from "@/components/ui/StatusDot"
import { useMarkTabActivity, useTabShown } from "@/contexts/TabContext"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useLoaded } from "@/hooks/useLoaded"
import { ComposerDock, useComposerDock } from "@/features/chat/ComposerDock"
import { piDraftKey, useComposerDraft } from "@/features/chat/composer/useComposerDraft"
import { stageChip } from "@/features/chat/composer/composerChips"
import { commentLabel, readAnswerPassage } from "@/features/conversation/answerPassage"
import { useOpenFile } from "@/features/editor/FilePanel"
import {
  type LiveThreadState, type LiveNotice, type ContextUsage, type Dialog, type Harness, type ModelRef,
  type NoticeAction, type OutgoingImage, type TakenBackMessage, type ThreadCommand, type ThreadSummary, fetchThreadCommands, liveThread,
  type PiFileScope,
} from "@/lib/client"
import { firstNamedModel, INHERITED_MODEL, isTurnInProgress, modelRefFor, selectableHarnesses } from "@/lib/domain/threads"
import { sendModeOf, withLead } from "@/lib/workbenchLead"
import { typedPrompt } from "@/features/threads/skillText"
import { SecretRequestCard } from "@/features/threads/SecretRequestCard"
import { useHarnesses } from "@/features/threads/threadLists"
import { useThreadActions, useThreadSelector } from "@/features/threads/useThread"
import { PendingMessages } from "@/features/threads/PendingMessages"
import { isEngineOutdated, type HeldFollowUps } from "@/features/threads/useThreadFollowUps"
import { useThreadSecrets } from "@/features/threads/useThreadSecrets"
import { isBtwCommand, parseSideQuestion } from "./btw"
import type { ContextBreakdown } from "./contextUsage"
import { useLiveOpenFileRequests } from "./openFile"
import { imageRefusal, PiComposer, returnedMessage, takenBackMessage, type Notice, type PiInsertion, type PiSubmit } from "./PiComposer"
import { piModelOf } from "./piModels"
import type { HarnessChoice, PiModelControls, PiTopBarHeader, PiUsageStats } from "./PiTopBar"
import { ThreadTranscript, type ThreadTranscriptSearch, type ThreadTurnActions } from "./ThreadTranscript"
import type { ExtensionDialog, PiCommand } from "./types"
import { describeError } from "@/lib/utils"

/** What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read. */
export type ThreadHeaderProps = PiTopBarHeader & { summary: ThreadSummary | null }

const SHELL_REFUSAL = "Shell commands (!) are not available in this chat"
const OFFLINE_NOTICE = "Disconnected, retrying"

// ---- Model controls

/** A started thread's harness, shown but not offered for a switch: the engine refuses to move a thread to another harness. */
export function fixedHarness(choice: HarnessChoice): HarnessChoice {
  return { ...choice, harnesses: choice.harnesses.filter(({ id }) => id === choice.harness) }
}

/**
 * Model, thinking and harness controls over `harnesses`, showing `current` (none: nothing picked yet); a pick reaches `onChange`.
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
      // By name, not identity: a dropdown may hand back a control of an earlier render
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

// ---- Header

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

// ---- Composer

const NO_COMMANDS: PiCommand[] = []

function piCommandOf(command: ThreadCommand): PiCommand {
  const source = command.source === "prompt" || command.source === "skill" ? command.source : "extension"
  return { name: command.name, description: command.description, source }
}

async function loadCommands(threadId: string): Promise<PiCommand[]> {
  const commands = await fetchThreadCommands(threadId)
  return commands.map(piCommandOf)
}

interface CommandsRequest {
  threadId: string
  commands: Promise<PiCommand[]>
  hasFailed: boolean
}

const commandsOf = (request: CommandsRequest) => request.commands

/**
 * The thread's slash commands, read only when asked for: reading them starts the thread's harness process.
 *
 * - `requestCommands` reads them once
 * - `awaitCommands` answers that read, or reads again after it failed
 */
function useThreadCommands(threadId: string) {
  const latestRequest = useRef<CommandsRequest | null>(null)
  const [request, setRequest] = useState<CommandsRequest | null>(null)

  const read = useCallback(() => {
    const next: CommandsRequest = { threadId, commands: loadCommands(threadId), hasFailed: false }
    next.commands.catch(() => { next.hasFailed = true })
    latestRequest.current = next
    setRequest(next)
    return next.commands
  }, [threadId])
  const requestCommands = useCallback(() => {
    if (latestRequest.current?.threadId !== threadId) void read()
  }, [threadId, read])
  const awaitCommands = useCallback(() => {
    const latest = latestRequest.current
    const isReusable = latest?.threadId === threadId && !latest.hasFailed
    return isReusable ? latest.commands : read()
  }, [threadId, read])

  const currentRequest = request?.threadId === threadId ? request : null
  const { value, error } = useLoaded(currentRequest, commandsOf)
  const isLoading = currentRequest !== null && value === undefined && !error
  return { commands: value ?? NO_COMMANDS, isLoading, requestCommands, awaitCommands }
}

/** `/name args` naming a listed command, as that command's call; null for any other text. */
function commandCallOf(text: string, commands: PiCommand[]): { name: string; args: string; source: PiCommand["source"] } | null {
  const match = /^\/(\S+)\s*([\s\S]*)$/.exec(text.trim())
  const command = match && commands.find(({ name }) => name === match[1])
  if (!command) return null
  return { name: command.name, args: match[2], source: command.source }
}

/** A live notice as a composer notice; its action runs `runCommand` (a `command` action) or opens its link in a new tab. */
function composerNotice(notice: LiveNotice, runCommand: (name: string, args: string) => void): Notice {
  const { id, level, text, action } = notice
  if (!action) return { id, text, tone: level }
  return { id, text, tone: level, action: { label: action.label, run: () => runNoticeAction(action, runCommand) } }
}

function runNoticeAction(action: NoticeAction, runCommand: (name: string, args: string) => void) {
  if (action.kind === "command") runCommand(action.name, action.args ?? "")
  else window.open(action.url, "_blank", "noopener,noreferrer")
}

/** The composer's dialog for an open extension dialog; secret requests show as cards instead. */
function composerDialog(dialog: Dialog | null): ExtensionDialog | undefined {
  if (!dialog) return undefined
  const { request } = dialog
  const id = request.requestId
  if (request.kind === "select") return { id, method: "select", title: request.title, options: request.options }
  if (request.kind === "confirm") return { id, method: "confirm", title: request.title, message: request.message ?? undefined }
  if (request.multiline) return { id, method: "editor", title: request.title, prefill: request.prefill ?? undefined }
  return { id, method: "input", title: request.title, placeholder: request.placeholder ?? undefined }
}

// ---- Live state: each selector answers a field or a primitive, so the view re-renders only when it changes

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

/** The transcript: the only part of the view that follows a streamed delta. While the thread runs in a tab that is not shown, it keeps the transcript it had. */
function LiveThreadTranscript({ threadId, ...props }: { threadId: string } & Omit<ComponentProps<typeof ThreadTranscript>, "transcript">) {
  const isLive = useThreadSelector(threadId, selectIsLive)
  const isPaused = !useTabShown() && isLive
  const heldTranscript = useMemo(() => isPaused ? selectTranscript(liveThread(threadId).store.get()) : null, [threadId, isPaused])
  const transcript = useThreadSelector(threadId, (state) => heldTranscript ?? selectTranscript(state))
  return <ThreadTranscript transcript={transcript} {...props} />
}

export interface ThreadViewProps {
  threadId: string
  cwd: string
  /** Whose files `@` completes; the thread's folder by default. */
  files?: PiFileScope
  /** `docked` keeps the composer at the bottom (a side panel), `tab` lifts it under the greeting while the thread is empty. */
  layout?: "docked" | "tab"
  renderHeader?: (header: ThreadHeaderProps) => ReactNode
  /** Controls of the composer's action row after its "+" menu (a tab's repo label). */
  composerLeading?: (header: ThreadHeaderProps) => ReactNode
  /** The readout before the composer's dictation button (a tab's cost and cached share). */
  composerTrailing?: (header: ThreadHeaderProps) => ReactNode
  insertion?: PiInsertion | null
  onInserted?: () => void
  lead?: string
  onLeadSent?: () => void
  /** Submitted once the thread is read (a new thread's first message) and reported through `onFirstSubmitted`; a failed one goes into the composer. */
  firstSubmit?: PiSubmit | null
  onFirstSubmitted?: () => void
  /** Runs a `!` (`context` true: the next message's context) or `!!` command; absent, shell commands are refused. */
  onShell?: (command: string, context: boolean) => Promise<void>
  /** Takes a `/btw` side question and its images instead of the thread; rejects when it was not delivered. */
  onSideQuestion?: (text: string, images: OutgoingImage[]) => Promise<void>
  /** Holds Alt+Enter sends while the thread runs; absent, they go to the harness's own queue. */
  followUps?: HeldFollowUps
  turnActions?: ThreadTurnActions
  search?: ThreadTranscriptSearch
  /** What the context is made of; the header's context readout opens it. */
  contextBreakdown?: ContextBreakdown | null
  /** Pinned above the composer's notices, beside the secret request cards (the subagent roster). */
  composerRoster?: ReactNode
  /** Panels beside the thread's column (the factory panel, /btw). */
  aside?: ReactNode
}

/**
 * One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests.
 *
 * - `insertion` goes into the composer once it is enabled (a quote, a canvas screenshot), `onInserted` follows
 * - `lead` leads the next prompt once (a PDF chat's `Text: <path>`, a moved file's new path), `onLeadSent` follows. Commands never carry it
 * - A refused or failed send keeps the draft and shows why with the composer's notices
 */
export function ThreadView({
  threadId, cwd, files, layout = "docked", renderHeader, composerLeading, composerTrailing, insertion, onInserted, lead, onLeadSent,
  firstSubmit = null, onFirstSubmitted, onShell, onSideQuestion, followUps, turnActions, search,
  contextBreakdown, composerRoster, aside,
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
  const harnesses = useHarnesses()
  const secrets = useThreadSecrets(threadId)
  const { commands, isLoading: areCommandsLoading, requestCommands, awaitCommands } = useThreadCommands(threadId)
  const [notice, setNotice] = useState<Notice | null>(null)
  const [returned, setReturned] = useState<PiInsertion | null>(null)
  const [column, setColumn] = useState<HTMLDivElement | null>(null)
  const isRunning = isTurnInProgress(status)
  // A message sent and a model turn that ended count as the tab's activity (the tab picker's order)
  const markActivity = useMarkTabActivity()
  const wasRunning = useRef(isRunning)
  useEffect(() => {
    if (wasRunning.current && !isRunning) markActivity()
    wasRunning.current = isRunning
  }, [isRunning, markActivity])
  const dock = useComposerDock(layout === "tab" && isEmpty && !firstSubmit)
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
    summary,
    tone: toneOf(summary, connection === "open"),
    controls: { ...controls, stats: usageStatsOf(contextUsage), context: contextBreakdown, harnessSessionId: summary?.harnessSessionId },
    harnessChoice: harnessChoice && fixedHarness(harnessChoice),
    column,
  }

  // The lead already sent: one the owner has not cleared yet never leads a second prompt
  const sentLead = useRef<string | null>(null)
  useEffect(() => {
    if (!lead) sentLead.current = null
  }, [lead])

  // `/compact` sent with Alt+Enter while a turn runs waits for it to end: compacting now would abort it
  const pendingCompact = useRef<{ instructions?: string } | null>(null)
  useEffect(() => {
    if (isRunning || !pendingCompact.current) return
    const { instructions } = pendingCompact.current
    pendingCompact.current = null
    actions.command("compact", instructions ?? "").catch(showError)
  }, [isRunning, actions, showError])

  // A handler may return a promise: its rejection is shown, a handler returning nothing is unaffected.
  // A failed edit gives its text back to the composer unless the user has typed a draft meanwhile
  const [, setDraft] = useComposerDraft(piDraftKey(threadId))
  const reportingTurnActions = useMemo<ThreadTurnActions | undefined>(() => {
    if (!turnActions) return undefined
    const { onFork, onEdit } = turnActions
    return {
      onFork: onFork && ((checkpointId) => void Promise.resolve(onFork(checkpointId)).catch(showError)),
      onEdit: onEdit && ((prompt, text) => void Promise.resolve(onEdit(prompt, text)).catch((reason) => {
        showError(reason)
        setDraft((current) => current || typedPrompt(text))
      })),
    }
  }, [turnActions, showError, setDraft])

  const runShell = async (command: string, context: boolean): Promise<boolean> => {
    if (!onShell) {
      setNotice({ id: "shell", text: SHELL_REFUSAL, tone: "warning" })
      return false
    }
    await onShell(command, context)
    return true
  }

  const refuseImages = (what: string): false => {
    setNotice({ id: "images", text: imageRefusal(what), tone: "warning" })
    return false
  }

  /** Send `text` as the command or message it is; false when it was refused. */
  const sendPrompt = async (text: string, images: OutgoingImage[], mode: PiSubmit["mode"]): Promise<boolean> => {
    const hasImages = images.length > 0
    const isSlashText = text.trim().startsWith("/")
    // Without images an unreadable list leaves the text a message; with them it could name an extension command, which takes none
    const listed = !isSlashText ? NO_COMMANDS : await awaitCommands().catch((reason: unknown) => {
      if (hasImages) throw reason
      return NO_COMMANDS
    })
    const commandCall = commandCallOf(text, listed)
    if (commandCall && !hasImages) {
      await actions.command(commandCall.name, commandCall.args)
      return true
    }
    if (commandCall?.source === "extension") return refuseImages(`/${commandCall.name}`)
    // A led command would no longer open the message, and so not be expanded
    const isLeadOwed = !commandCall && lead !== sentLead.current
    const ledText = withLead(text, isLeadOwed ? lead : undefined)
    // The engine queues steers and follow-ups; the browser holds only what the engine could not take
    const isHeld = followUps !== undefined && followUps.waiting !== null
    if (isHeld) followUps.hold(ledText, images)
    else {
      await actions.send(ledText, images, sendModeOf(mode, isRunning)).catch((reason: unknown) => {
        if (!followUps || !isEngineOutdated(reason)) throw reason
        followUps.hold(ledText, images)
      })
    }
    if (ledText !== text) {
      sentLead.current = lead ?? null
      onLeadSent?.()
    }
    return true
  }

  const submit = async ({ action, images, mode }: PiSubmit): Promise<boolean> => {
    setNotice(null)
    markActivity()
    try {
      if (action.kind === "bash") return await runShell(action.command, !action.excludeFromContext)
      if (action.kind === "compact") {
        if (mode === "followUp" && isRunning) pendingCompact.current = { instructions: action.instructions }
        else await actions.command("compact", action.instructions ?? "")
        return true
      }
      const outgoing = images.map(({ mimeType, data }) => ({ mimeType, data }))
      if (onSideQuestion && isBtwCommand(action.text)) {
        if (outgoing.length > 0 && parseSideQuestion(action.text) === null) return refuseImages("/btw without a question")
        await onSideQuestion(action.text, outgoing)
        return true
      }
      return await sendPrompt(action.text, outgoing, mode)
    } catch (reason) {
      showError(reason)
      return false
    }
  }

  const submitFirst = useEffectEvent(async (first: PiSubmit) => {
    const submission = submit(first)
    // Before it settles: a view mounted again meanwhile must not send it twice
    onFirstSubmitted?.()
    if (await submission) return
    setReturned(returnedMessage(first.action, first.images.map(({ attachment }) => attachment)))
  })
  const isFirstSent = useRef(false)
  useEffect(() => {
    if (!firstSubmit || isFirstSent.current || !isLoaded) return
    isFirstSent.current = true
    void submitFirst(firstSubmit)
  }, [firstSubmit, isLoaded])

  /** Put `messages` into the composer as one insertion: it holds one at a time, a second would replace the first. */
  const editTakenBack = (messages: TakenBackMessage[]) => {
    if (messages.length === 0) return
    const text = messages.map((message) => typedPrompt(message.text)).filter(Boolean).join("\n\n")
    setReturned(takenBackMessage(text, messages.flatMap(({ images }) => images)))
  }
  const takeBackHeld = () => followUps?.takeBack() ?? []

  /** Stop the turn; answers no texts for the draft, as what comes back goes in with its images. */
  const interrupt = async (): Promise<string[]> => {
    const { returned: messages, error: failure } = await actions.interrupt()
    if (failure !== null) showError(failure)
    editTakenBack([...messages, ...takeBackHeld()])
    return []
  }

  const connectionNotice: Notice | null = connection === "offline" ? { id: "closed", text: OFFLINE_NOTICE, tone: "error" } : null
  const readNotice: Notice | null = error ? { id: "read", text: error, tone: "error" } : null
  const waitingNotice: Notice | null = followUps?.waiting
    ? { id: "waiting", text: followUps.waiting, tone: "info", action: { label: "Take back", run: () => editTakenBack(takeBackHeld()), disabled: followUps.isSending } }
    : null
  const viewNotices = [connectionNotice, readNotice, waitingNotice, notice].filter((shown): shown is Notice => shown !== null)
  const runNoticeCommand = (name: string, args: string) => void actions.command(name, args).catch(showError)
  const notices = [...viewNotices, ...liveNotices.map((live) => composerNotice(live, runNoticeCommand))]
  const secretCards = secrets.requests.map((request) => (
    <SecretRequestCard
      key={request.requestId}
      request={request}
      onAnswer={(reference) => secrets.answer(request.requestId, reference)}
      onDecline={() => secrets.decline(request.requestId)}
    />
  ))
  const hasRoster = secretCards.length > 0 || composerRoster !== undefined
  const roster = hasRoster ? <>
    {composerRoster}
    {secretCards.length > 0 && <div className="pointer-events-auto mx-auto mb-2 flex w-full max-w-2xl flex-col gap-2">{secretCards}</div>}
  </> : undefined

  return (
    <div className="flex min-h-0 min-w-0 flex-1">
      <section ref={mountColumn} className="relative flex min-h-0 min-w-0 flex-1 flex-col">
        {renderHeader?.(header)}
        <LiveThreadTranscript
          threadId={threadId}
          fileLinks={fileLinks}
          paddingBottom={dock.paddingBottom}
          onColumnChange={setColumn}
          turnActions={reportingTurnActions}
          search={search}
          interactive
        />
        {column && (
          <PassageComments
            key={threadId}
            root={column}
            read={readAnswerPassage}
            onComment={(passage, note) => stageChip(piDraftKey(threadId), { label: commentLabel(note), text: passageMessage(passage, note) })}
            onAsk={onSideQuestion && ((passage, question) => onSideQuestion(`/btw ${passageMessage(passage, question)}`, []))}
          />
        )}
        <ComposerDock dock={dock}>
          <PiComposer
            sessionKey={threadId}
            files={files ?? { cwd }}
            running={isRunning}
            disabled={!isLoaded}
            commands={commands}
            areCommandsLoading={areCommandsLoading}
            onType={requestCommands}
            dialog={composerDialog(dialog)}
            pending={<PendingMessages threadId={threadId} held={followUps?.texts} onEdit={(message) => editTakenBack([message])} />}
            notices={notices}
            statusLines={statusLines}
            editorText={null}
            roster={roster}
            insertion={returned ?? insertion}
            onInserted={returned ? () => setReturned(null) : onInserted}
            leading={composerLeading?.(header)}
            trailing={composerTrailing?.(header)}
            onSubmit={submit}
            onAbort={interrupt}
            onAnswerDialog={answerDialog}
          />
        </ComposerDock>
      </section>
      {aside}
    </div>
  )
}
