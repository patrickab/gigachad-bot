// One agent thread at phone width: its live transcript, what it waits on the user for, its notices and the message field.
// - A message starts a turn; during a turn it steers it or is queued as a follow-up, changeable until the agent reads it
// - `!` and `!!` run a shell command where the caller gives a shell, `/compact` compacts the context
// - Stop interrupts the turn and puts waiting messages, images included, back into the draft
"use client"

import { GitBranch } from "lucide-react"
import { useEffect, useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { cn, describeError } from "@/lib/utils"
import { StatusDot } from "@/components/ui/StatusDot"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { LOST_IMAGES_NOTICE, useThreadActions, useThreadSelector } from "@/features/threads/useThread"
import { PendingMessages } from "@/features/threads/PendingMessages"
import { actionName, composerAction, imageRefusal, SHELL_REFUSAL, type CommandAction } from "@/features/threads/composerAction"
import { runNoticeAction } from "@/features/threads/noticeAction"
import { selectHasOutput, selectMessageCount, selectOwnMessage, selectQuestion } from "@/features/threads/recordedContent"
import { returnedPrompt } from "@/features/threads/skillText"
import { compactAfterTurn, useFailedCompaction, useThreadFollowUps } from "@/features/threads/useThreadFollowUps"
import { fetchThreadCommands, liveThread } from "@/lib/client"
import type { ConnectionState, LiveThreadState, ModelRef, TakenBackMessage } from "@/lib/client"
import { isTurnInProgress, sessionSkillText, SKILL_CALL } from "@/lib/domain/threads"
import { cancelInteraction, interactionPainted, setStreaming } from "@/lib/perf"
import { filesOfMessage, isImageFile, outgoingImages } from "../composerFiles"
import { addToDraft, threadDraftKey, updateDraft, type DraftMessage } from "../drafts"
import { MobileComposer, type ComposerSendMode } from "../MobileComposer"
import { EmptyNote } from "../ui"
import { ImageViewerProvider } from "./ImageViewer"
import { ThreadModelPicker } from "./ThreadModelPicker"
import { ThreadRequests } from "./ThreadRequests"
import { TranscriptList } from "./TranscriptList"
import { NOTICE_TONE } from "./transcriptParts"

export interface PreparedPrompt {
  text: string
  /** Runs once the engine accepted the message, or it is held as a follow-up. */
  onSent?: () => void
}

interface ThreadConversationProps {
  threadId: string
  beforeSend?: (text: string) => PreparedPrompt
  /** Runs a `!` command (`context` true: its output goes with the next message) or a `!!` one; absent, both are refused. */
  onShell?: (command: string, context: boolean) => Promise<void>
}

const CONNECTION_LABEL: Record<Exclude<ConnectionState, "open">, string> = {
  connecting: "Connecting…",
  reconnecting: "Reconnecting…",
  offline: "Offline, retrying",
}

const selectStatus = (state: LiveThreadState) => state.thread.transcript.status
const selectModel = (state: LiveThreadState) => state.summary?.model ?? null
const selectIsReadOnly = (state: LiveThreadState) => state.summary?.isReadOnly ?? null
const selectIsLoaded = (state: LiveThreadState) => state.isLoaded
const selectIsEmpty = ({ isLoaded, thread }: LiveThreadState) => isLoaded && thread.transcript.items.length === 0 && !thread.transcript.streaming
const selectConnection = (state: LiveThreadState) => state.connection
const selectError = (state: LiveThreadState) => state.error
const selectNotices = (state: LiveThreadState) => state.notices

const selectIsWhole = (state: LiveThreadState) => state.thread.earlier === null
const selectIsStreaming = (state: LiveThreadState) => state.thread.transcript.streaming !== null

/** Records for performance what the conversation has painted of its thread. */
function useThreadMarks(threadId: string) {
  const isLoaded = useThreadSelector(threadId, selectIsLoaded)
  const isWhole = useThreadSelector(threadId, selectIsWhole)
  const isStreaming = useThreadSelector(threadId, selectIsStreaming)
  const ownMessage = useThreadSelector(threadId, selectOwnMessage)
  const question = useThreadSelector(threadId, selectQuestion)
  const hasOutput = useThreadSelector(threadId, selectHasOutput)
  const status = useThreadSelector(threadId, selectStatus)
  const readError = useThreadSelector(threadId, selectError)

  useEffect(() => {
    if (!isLoaded) return
    const painted = { key: threadId, count: selectMessageCount(liveThread(threadId).store.get()) }
    interactionPainted("open_session", "first", painted)
    interactionPainted("return_session", "shown", painted)
    interactionPainted("new_session", "ready")
    if (isWhole) interactionPainted("open_session", "complete", painted)
  }, [threadId, isLoaded, isWhole])

  useEffect(() => {
    if (isLoaded || readError === null) return
    cancelInteraction("open_session")
    cancelInteraction("return_session")
    cancelInteraction("new_session")
  }, [isLoaded, readError])

  const key = `thread:${threadId}`
  useEffect(() => {
    if (ownMessage !== null) interactionPainted("send", "own_message", { key })
  }, [key, ownMessage])
  useEffect(() => {
    if (question !== null && hasOutput) interactionPainted("send", "first_output", { key })
  }, [key, question, hasOutput])
  // A turn that failed writes no output
  useEffect(() => {
    if (status === "failed") cancelInteraction("send")
  }, [status])

  useEffect(() => {
    setStreaming(isStreaming)
    return () => setStreaming(false)
  }, [isStreaming])
}

function ThreadConnection({ connection }: { connection: ConnectionState }) {
  if (connection === "open") return null
  return (
    <p role="status" aria-label="Thread connection" className="flex items-center gap-1.5 px-3 py-1 text-xs text-ink-subtle">
      <StatusDot tone={connection === "offline" ? "error" : "active"} />
      {CONNECTION_LABEL[connection]}
    </p>
  )
}

function ThreadNotices({ threadId, onCommand }: { threadId: string; onCommand: (name: string, args: string) => void }) {
  const notices = useThreadSelector(threadId, selectNotices)
  if (notices.length === 0) return null
  return (
    <div className="max-h-32 shrink-0 overflow-y-auto px-3 py-1">
      {notices.map(({ id, level, text, action }) => (
        <p key={id} role={level === "error" ? "alert" : "status"} className={cn("whitespace-pre-wrap break-words text-xs", NOTICE_TONE[level])}>
          {text}
          {action && <button type="button" className="ml-2 min-h-11 underline" onClick={() => runNoticeAction(action, onCommand)}>{action.label}</button>}
        </p>
      ))}
    </div>
  )
}

function ThreadPlace({ threadId }: { threadId: string }) {
  const { state } = useThreadWorkspaceState(threadId)
  const isReadOnly = useThreadSelector(threadId, selectIsReadOnly)
  if (!state?.workspace || !isReadOnly) return null
  return (
    <span className="flex shrink-0 items-center gap-1 whitespace-nowrap text-xs text-ink-muted">
      <GitBranch aria-hidden className="h-3.5 w-3.5" />
      Read-only
    </span>
  )
}

export function ThreadConversation({ threadId, beforeSend, onShell }: ThreadConversationProps) {
  const status = useThreadSelector(threadId, selectStatus)
  const model = useThreadSelector(threadId, selectModel)
  const isLoaded = useThreadSelector(threadId, selectIsLoaded)
  const isEmpty = useThreadSelector(threadId, selectIsEmpty)
  const connection = useThreadSelector(threadId, selectConnection)
  const readError = useThreadSelector(threadId, selectError)
  const actions = useThreadActions(threadId)
  const followUps = useThreadFollowUps(threadId)
  const [actionError, setActionError] = useState<string | null>(null)
  const [compactionFailure, forgetCompactionFailure] = useFailedCompaction(threadId)
  const compactionError = compactionFailure === undefined ? null : describeError(compactionFailure)
  const isRunning = isTurnInProgress(status)
  useThreadMarks(threadId)
  // A held message goes out after the turn, or later: its wait is not the send's
  useEffect(() => {
    if (followUps.waiting !== null) cancelInteraction("send")
  }, [followUps.waiting])

  const runTypedCommand = async (action: CommandAction, mode: ComposerSendMode) => {
    if (action.kind === "bash") {
      if (!onShell) throw new Error(SHELL_REFUSAL)
      return onShell(action.command, !action.excludeFromContext)
    }
    const instructions = action.instructions ?? ""
    if (mode === "followUp") compactAfterTurn(threadId, instructions)
    else await actions.command("compact", instructions)
  }

  const send = async (text: string, mode: ComposerSendMode, files: readonly File[]) => {
    forgetCompactionFailure()
    const action = composerAction(text, text)
    if (action.kind !== "prompt") {
      // No message will be painted; during a turn a running wait belongs to an earlier message
      if (mode === "prompt") cancelInteraction("send")
      if (files.length > 0) throw new Error(imageRefusal(actionName(action)))
      return runTypedCommand(action, mode)
    }
    if (!files.every(isImageFile)) throw new Error("An agent takes images only")
    const images = await outgoingImages(files)
    // Reading the commands starts the session's process, so only for a call; without them the library may still know it
    const called = SKILL_CALL.test(text) ? sessionSkillText(text, await fetchThreadCommands(threadId).catch(() => [])) : text
    const prompt: PreparedPrompt = beforeSend?.(called) ?? { text: called }
    // A reload brings a stored prompt back as a held one, so the draft must not bring it back too
    const dropFromDraft = () => updateDraft(threadDraftKey(threadId), { outgoing: { text: "", files: [] } })
    await followUps.send(prompt.text, images, mode === "followUp" ? "followUp" : "steer", { onStored: dropFromDraft })
    prompt.onSent?.()
  }

  const draftOf = (messages: TakenBackMessage[]): DraftMessage => ({
    text: messages.flatMap(({ text }) => returnedPrompt(text) || []).join("\n\n"),
    files: messages.flatMap(filesOfMessage),
  })

  const interrupt = async (): Promise<DraftMessage> => {
    setActionError(null)
    if (!isRunning) return draftOf(followUps.takeBack())
    const { returned, error, lost } = await actions.interrupt()
    if (error !== null) setActionError(describeError(error))
    void lost?.then((lostMessages) => {
      if (lostMessages.length === 0) return
      addToDraft(threadDraftKey(threadId), draftOf(lostMessages), "front")
      setActionError(LOST_IMAGES_NOTICE)
    })
    return draftOf([...returned, ...followUps.takeBack()])
  }

  const runNoticeCommand = (name: string, args: string) => {
    setActionError(null)
    actions.command(name, args).catch((reason: unknown) => setActionError(describeError(reason)))
  }

  const changeModel = (picked: ModelRef) => {
    setActionError(null)
    actions.setModel(picked).catch((reason: unknown) => setActionError(describeError(reason)))
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <ThreadConnection connection={connection} />
      <ErrorText className="px-3 py-1">{readError ?? actionError ?? compactionError}</ErrorText>
      {!isLoaded && <p className="px-3 py-2 text-sm text-ink-faint">Loading…</p>}
      {isEmpty && !isRunning && <EmptyNote>No messages yet</EmptyNote>}
      <ImageViewerProvider><TranscriptList threadId={threadId} /></ImageViewerProvider>
      <ThreadRequests threadId={threadId} />
      <ThreadNotices threadId={threadId} onCommand={runNoticeCommand} />
      <MobileComposer
        isRunning={isRunning}
        disabled={!isLoaded}
        canSendWhileRunning
        accept="image/*"
        draftKey={threadDraftKey(threadId)}
        sendRecord={{ key: `thread:${threadId}` }}
        above={(addToDraft) => <>
          <PendingMessages threadId={threadId} held={followUps.texts} onEdit={(message) => addToDraft(draftOf([message]))} touch />
        </>}
        waiting={followUps.waiting}
        isSendingQueued={followUps.isSending}
        onSend={send}
        onInterrupt={interrupt}
        controls={<><ThreadModelPicker current={model} onChange={changeModel} /><ThreadPlace threadId={threadId} /></>}
      />
    </div>
  )
}
