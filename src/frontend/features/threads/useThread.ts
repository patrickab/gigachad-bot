// A view's hold on one agent thread: its live summary and transcript (`liveThread.ts`) plus the actions the user takes on it.
// Every action is one call of `lib/backend/api/threads.ts`; the result arrives as events on the thread, not as a return value.
// Exceptions: `rewind` re-reads the thread itself (the engine emits no item removal), `fork` answers the new thread.
import { useEffect, useMemo, useSyncExternalStore } from "react"
import {
  answerThreadDialog, archiveThread, injectThreadContext, interruptThread, pinThread, putThreadModel, rewindThread,
  runThreadCommand, sendToThread,
} from "@/lib/backend/api"
import { liveThread, type LiveThread } from "./liveThread"
import { forkThread } from "./threadLists"
import type { CheckpointId, Json, ModelRef, OutgoingImage, SendMode, ThreadSummary } from "./types"

export interface ThreadActions {
  send: (text: string, images?: OutgoingImage[], mode?: SendMode) => Promise<void>
  interrupt: () => Promise<void>
  setModel: (model: ModelRef) => Promise<void>
  command: (name: string, args: string) => Promise<void>
  answerDialog: (dialogId: string, answer: Json) => Promise<void>
  /** Context the next turn sees, not a user message (workbench file state, diff comments). */
  injectContext: (text: string) => Promise<void>
  pin: (pinned: boolean) => Promise<void>
  archive: (archived: boolean) => Promise<void>
  /** Drop every turn after the checkpoint's, with `restoreFiles` its file changes too; resolves once re-read. */
  rewind: (checkpointId: CheckpointId, restoreFiles: boolean) => Promise<void>
  /** A new thread holding the transcript up to the checkpoint. */
  fork: (checkpointId: CheckpointId) => Promise<ThreadSummary>
}

function threadActions(threadId: string, live: LiveThread): ThreadActions {
  return {
    send: (text, images = [], mode = "prompt") => sendToThread(threadId, text, images, mode),
    interrupt: () => interruptThread(threadId),
    setModel: (model) => putThreadModel(threadId, model),
    command: (name, args) => runThreadCommand(threadId, name, args),
    answerDialog: (dialogId, answer) => answerThreadDialog(threadId, dialogId, answer),
    injectContext: (text) => injectThreadContext(threadId, text),
    pin: (pinned) => pinThread(threadId, pinned),
    archive: (archived) => archiveThread(threadId, archived),
    rewind: async (checkpointId, restoreFiles) => {
      await rewindThread(threadId, checkpointId, restoreFiles)
      await live.reread()
    },
    fork: (checkpointId) => forkThread(threadId, checkpointId),
  }
}

/** Hold `threadId` live while mounted. `summary` is null until the first read answers. */
export function useThread(threadId: string) {
  const live = liveThread(threadId)
  useEffect(() => live.attach(), [live])
  const state = useSyncExternalStore(live.store.subscribe, live.store.get, live.store.get)
  const actions = useMemo(() => threadActions(threadId, live), [threadId, live])
  return {
    summary: state.summary,
    transcript: state.thread.transcript,
    contextUsage: state.thread.contextUsage,
    isLoaded: state.isLoaded,
    connection: state.connection,
    error: state.error,
    actions,
  }
}
