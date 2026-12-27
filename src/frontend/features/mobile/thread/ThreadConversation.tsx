// One agent thread at phone width (contract mobile-ui): live transcript, open dialog and secret requests, held
// follow-ups and the composer with the model picker; used by `/m/thread` and the workbench's chat sheet.
// - Everything is read from `features/threads`' live state on every render, never copied: after the phone sleeps or
//   changes network the data layer resumes the thread and the view redraws from it, nothing lost or repeated
// - Re-render scope: this component selects only chrome (status, model, connection); `TranscriptList` alone follows deltas
// - Beside the model picker stands "Read-only" while a session with a workspace only reads the main checkout (contract
//   reading-session), by the live summary's `isReadOnly`; else nothing
// - Sends while idle start a turn; while a turn is in progress, also one waiting for an answer, the user steers or queues a
//   follow-up, both held by the engine and changeable until the agent reads them (`PendingMessages`); Stop interrupts and
//   puts their texts back into the draft
// - The thread's live notices (e.g. why a queued follow-up could not start) stand above the composer for as long as the
//   data layer holds them, errors as alerts; their actions are not offered here
// - Images of a message taken back, from the engine's queue or held here, come back into the draft with its text
// - `beforeSend` rewrites sent and held texts alike; `onSent` follows either, so a one-time lead is used once
// - Marks in the performance records what it has painted of the thread (`useThreadMarks`)
"use client"

import { GitBranch } from "lucide-react"
import { useEffect, useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { cn, describeError } from "@/lib/utils"
import { StatusDot } from "@/components/ui/StatusDot"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { useThreadActions, useThreadSelector } from "@/features/threads/useThread"
import { PendingMessages } from "@/features/threads/PendingMessages"
import { typedPrompt } from "@/features/threads/skillText"
import { useThreadFollowUps } from "@/features/threads/useThreadFollowUps"
import { fetchThreadCommands, liveThread } from "@/lib/client"
import type { ConnectionState, LiveThreadState, ModelRef, TakenBackMessage, ThreadItem } from "@/lib/client"
import { isTurnInProgress, sessionSkillText, SKILL_CALL } from "@/lib/domain/threads"
import { cancelInteraction, interactionPainted, setStreaming } from "@/lib/perf"
import { filesOfMessage, isImageFile, outgoingImages } from "../composerFiles"
import type { DraftMessage } from "../drafts"
import { MobileComposer, type ComposerSendMode } from "../MobileComposer"
import { EmptyNote } from "../ui"
import { ThreadModelPicker } from "./ThreadModelPicker"
import { ThreadRequests } from "./ThreadRequests"
import { TranscriptList } from "./TranscriptList"
import { NOTICE_TONE } from "./transcriptParts"

interface ThreadConversationProps {
  threadId: string
  /** Rewrites a prompt before it is sent (the workbench file lead); absent: sent as typed */
  beforeSend?: (text: string) => string
  /** After a send the engine accepted, or a follow-up held for after the turn */
  onSent?: () => void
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
const selectLastPromptId = (state: LiveThreadState) => state.thread.transcript.items.findLast((item) => item.kind === "user")?.itemId

/** Whether the model has written text, reasoning or a tool call since the last message of the user. */
function selectHasReply({ thread: { transcript } }: LiveThreadState): boolean {
  const promptIndex = transcript.items.findLastIndex((item) => item.kind === "user")
  if (promptIndex === -1) return false
  const isModelOutput = ({ kind }: ThreadItem) => kind === "assistant" || kind === "reasoning" || kind === "toolCall"
  return transcript.streaming !== null || transcript.items.slice(promptIndex + 1).some(isModelOutput)
}

/** Marks what the conversation has painted of its thread; each mark is a no-op unless its interaction runs. */
function useThreadMarks(threadId: string) {
  const isLoaded = useThreadSelector(threadId, selectIsLoaded)
  const isWhole = useThreadSelector(threadId, selectIsWhole)
  const isStreaming = useThreadSelector(threadId, selectIsStreaming)
  const lastPromptId = useThreadSelector(threadId, selectLastPromptId)
  const hasReply = useThreadSelector(threadId, selectHasReply)
  const status = useThreadSelector(threadId, selectStatus)
  const readError = useThreadSelector(threadId, selectError)

  useEffect(() => {
    if (!isLoaded) return
    const painted = { key: threadId, count: liveThread(threadId).store.get().thread.transcript.items.length }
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
    if (lastPromptId !== undefined) interactionPainted("send", "own_message", { key })
  }, [key, lastPromptId])
  useEffect(() => {
    if (hasReply) interactionPainted("send", "first_output", { key })
  }, [key, lastPromptId, hasReply])
  // A turn that failed writes no output
  useEffect(() => {
    if (status === "failed") cancelInteraction("send")
  }, [status])

  useEffect(() => {
    setStreaming(isStreaming)
    return () => setStreaming(false)
  }, [isStreaming])
}

/** The thread's own connection while it is not open. */
function ThreadConnection({ connection }: { connection: ConnectionState }) {
  if (connection === "open") return null
  return (
    <p role="status" aria-label="Thread connection" className="flex items-center gap-1.5 px-3 py-1 text-xs text-ink-subtle">
      <StatusDot tone={connection === "offline" ? "error" : "active"} />
      {CONNECTION_LABEL[connection]}
    </p>
  )
}

/** The thread's live notices, errors announced at once. */
function ThreadNotices({ threadId }: { threadId: string }) {
  const notices = useThreadSelector(threadId, selectNotices)
  if (notices.length === 0) return null
  return (
    <div className="max-h-32 shrink-0 overflow-y-auto px-3 py-1">
      {notices.map(({ id, level, text }) => (
        <p key={id} role={level === "error" ? "alert" : "status"} className={cn("whitespace-pre-wrap break-words text-xs", NOTICE_TONE[level])}>
          {text}
        </p>
      ))}
    </div>
  )
}

/** Marks a session with a workspace that only reads the main checkout. */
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

export function ThreadConversation({ threadId, beforeSend, onSent }: ThreadConversationProps) {
  const status = useThreadSelector(threadId, selectStatus)
  const model = useThreadSelector(threadId, selectModel)
  const isLoaded = useThreadSelector(threadId, selectIsLoaded)
  const isEmpty = useThreadSelector(threadId, selectIsEmpty)
  const connection = useThreadSelector(threadId, selectConnection)
  const readError = useThreadSelector(threadId, selectError)
  const actions = useThreadActions(threadId)
  const followUps = useThreadFollowUps(threadId)
  const [actionError, setActionError] = useState<string | null>(null)
  const isRunning = isTurnInProgress(status)
  useThreadMarks(threadId)
  // A held message goes out after the turn, or later: its wait is not the send's
  useEffect(() => {
    if (followUps.waiting !== null) cancelInteraction("send")
  }, [followUps.waiting])

  const send = async (text: string, mode: ComposerSendMode, files: readonly File[]) => {
    if (!files.every(isImageFile)) throw new Error("An agent takes images only")
    const images = await outgoingImages(files)
    // Reading the commands starts the session's process, so only for a call; without them the library may still know it
    const called = SKILL_CALL.test(text) ? sessionSkillText(text, await fetchThreadCommands(threadId).catch(() => [])) : text
    const outgoing = beforeSend ? beforeSend(called) : called
    await followUps.send(outgoing, images, mode)
    onSent?.()
  }

  /** Messages taken back, for the draft. */
  const draftOf = (messages: TakenBackMessage[]): DraftMessage => ({
    text: messages.flatMap(({ text }) => typedPrompt(text) || []).join("\n\n"),
    files: messages.flatMap(filesOfMessage),
  })

  const interrupt = async (): Promise<DraftMessage> => {
    setActionError(null)
    if (!isRunning) return draftOf(followUps.takeBack())
    const { returned, error } = await actions.interrupt()
    if (error !== null) setActionError(describeError(error))
    return draftOf([...returned, ...followUps.takeBack()])
  }

  const changeModel = (picked: ModelRef) => {
    setActionError(null)
    actions.setModel(picked).catch((reason: unknown) => setActionError(describeError(reason)))
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <ThreadConnection connection={connection} />
      <ErrorText className="px-3 py-1">{readError ?? actionError}</ErrorText>
      {!isLoaded && <p className="px-3 py-2 text-sm text-ink-faint">Loading…</p>}
      {isEmpty && !isRunning && <EmptyNote>No messages yet</EmptyNote>}
      <TranscriptList threadId={threadId} />
      <ThreadRequests threadId={threadId} />
      <ThreadNotices threadId={threadId} />
      <MobileComposer
        isRunning={isRunning}
        disabled={!isLoaded}
        canSendWhileRunning
        accept="image/*"
        draftKey={`thread:${threadId}`}
        sendRecord={{ key: `thread:${threadId}` }}
        above={(addToDraft) => (
          <PendingMessages threadId={threadId} held={followUps.texts} onEdit={(message) => addToDraft(draftOf([message]))} touch />
        )}
        waiting={followUps.waiting}
        isSendingQueued={followUps.isSending}
        onSend={send}
        onInterrupt={interrupt}
        controls={<><ThreadModelPicker current={model} onChange={changeModel} /><ThreadPlace threadId={threadId} /></>}
      />
    </div>
  )
}
