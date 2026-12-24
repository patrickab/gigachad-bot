// One agent thread at phone width (contract mobile-ui): live transcript, open dialog and secret requests, held
// follow-ups and the composer with the model picker; used by `/m/thread` and the workbench's chat sheet.
// - Everything is read from `features/threads`' live state on every render, never copied: after the phone sleeps or
//   changes network the data layer resumes the thread and the view redraws from it, nothing lost or repeated
// - Re-render scope: this component selects only chrome (status, model, connection); `TranscriptList` alone follows deltas
<<<<<<< 2100459f94d7917b4b985af05a6b0eafe405d985
// - Sends while idle start a turn; while running the user steers or holds a follow-up, held per thread as
//   `useThreadFollowUps` does and sent as a prompt once the turn ends; Stop interrupts and puts held texts back
// - Beside the model picker stands where a session with a workspace is (contract reading-session): in its worktree, or only
//   reading the main checkout, by the live summary's `isReadOnly`; nothing for a session without a workspace
=======
// - Sends while idle start a turn; while running the user steers or queues a follow-up, both held by the engine and
//   changeable until the agent reads them (`PendingMessages`); Stop interrupts and puts their texts back into the draft
// - The draft holds no images: those of a message queued elsewhere are dropped on the way back, and the user is told
>>>>>>> 607c723ba7a021a54e66966f5c52fbe8d026466a
// - `beforeSend` rewrites sent and held texts alike; `onSent` follows either, so a one-time lead is used once
"use client"

import { GitBranch } from "lucide-react"
import { useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { StatusDot } from "@/components/ui/StatusDot"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { useThreadActions, useThreadSelector } from "@/features/threads/useThread"
import { PendingMessages } from "@/features/threads/PendingMessages"
import { typedPrompt } from "@/features/threads/skillText"
import { ThreadActivityLine } from "@/features/threads/ThreadActivityLine"
import { isEngineOutdated, useThreadFollowUps } from "@/features/threads/useThreadFollowUps"
import type { ConnectionState, LiveThreadState, ModelRef, TakenBackMessage } from "@/lib/client"
import { MobileComposer, type ComposerSendMode } from "../MobileComposer"
import { ThreadModelPicker } from "./ThreadModelPicker"
import { ThreadRequests } from "./ThreadRequests"
import { TranscriptList } from "./TranscriptList"
import { describeError } from "@/lib/utils"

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

const IMAGES_DROPPED = "The message had images. The phone's composer cannot hold them, so attach them again on the desktop."

const selectStatus = (state: LiveThreadState) => state.thread.transcript.status
const selectModel = (state: LiveThreadState) => state.summary?.model ?? null
const selectIsReadOnly = (state: LiveThreadState) => state.summary?.isReadOnly ?? null
const selectIsLoaded = (state: LiveThreadState) => state.isLoaded
const selectConnection = (state: LiveThreadState) => state.connection
const selectError = (state: LiveThreadState) => state.error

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

/** Where a session with a workspace is: in its worktree, or reading the main checkout. */
function ThreadPlace({ threadId }: { threadId: string }) {
  const { state } = useThreadWorkspaceState(threadId)
  const isReadOnly = useThreadSelector(threadId, selectIsReadOnly)
  if (!state?.workspace || isReadOnly === null) return null
  return (
    <span className="flex shrink-0 items-center gap-1 whitespace-nowrap text-xs text-ink-muted">
      <GitBranch aria-hidden className="h-3.5 w-3.5" />
      {isReadOnly ? "Read-only" : "Worktree"}
    </span>
  )
}

export function ThreadConversation({ threadId, beforeSend, onSent }: ThreadConversationProps) {
  const status = useThreadSelector(threadId, selectStatus)
  const model = useThreadSelector(threadId, selectModel)
  const isLoaded = useThreadSelector(threadId, selectIsLoaded)
  const connection = useThreadSelector(threadId, selectConnection)
  const readError = useThreadSelector(threadId, selectError)
  const actions = useThreadActions(threadId)
  const followUps = useThreadFollowUps(threadId)
  const [actionError, setActionError] = useState<string | null>(null)
  const isRunning = status === "running"

  const send = async (text: string, mode: ComposerSendMode) => {
    const outgoing = beforeSend ? beforeSend(text) : text
    if (followUps.waiting !== null) followUps.hold(outgoing, [])
    else {
      await actions.send(outgoing, [], mode).catch((reason: unknown) => {
        if (!isEngineOutdated(reason)) throw reason
        followUps.hold(outgoing, [])
      })
    }
    onSent?.()
  }

  /** The texts of messages taken off the queue, for the draft. */
  const draftTexts = (messages: TakenBackMessage[]): string[] => {
    if (messages.some(({ images }) => images.length > 0)) setActionError(IMAGES_DROPPED)
    return messages.flatMap(({ text }) => typedPrompt(text) || [])
  }

  const interrupt = async () => {
    setActionError(null)
    if (!isRunning) return followUps.takeBack()
    const { returned, error } = await actions.interrupt()
    const texts = draftTexts(returned)
    if (error !== null) setActionError(describeError(error))
    return [...texts, ...followUps.takeBack()]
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
      <TranscriptList threadId={threadId} />
      <ThreadRequests threadId={threadId} />
      <MobileComposer
        isRunning={isRunning}
        disabled={!isLoaded}
        canSendWhileRunning
        above={(addToDraft) => <>
          <ThreadActivityLine threadId={threadId} />
          <PendingMessages threadId={threadId} held={followUps.texts} onEdit={(message) => draftTexts([message]).forEach(addToDraft)} touch />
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
