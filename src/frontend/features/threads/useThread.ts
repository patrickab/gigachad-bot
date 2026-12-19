// A view's hold on one agent thread: its live summary and transcript (`liveThread.ts`) plus the actions the user takes on it.
// Every action is one call of `lib/backend/api/threads.ts`; the result arrives as events on the thread, not as a return value.
import { useEffect, useMemo, useSyncExternalStore } from "react"
import {
  answerThreadDialog, archiveThread, injectThreadContext, interruptThread, pinThread, putThreadModel, runThreadCommand,
  sendToThread,
} from "@/lib/backend/api"
import { liveThread } from "./liveThread"
import type { Json, ModelRef, OutgoingImage, SendMode } from "./types"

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
}

function threadActions(threadId: string): ThreadActions {
  return {
    send: (text, images = [], mode = "prompt") => sendToThread(threadId, text, images, mode),
    interrupt: () => interruptThread(threadId),
    setModel: (model) => putThreadModel(threadId, model),
    command: (name, args) => runThreadCommand(threadId, name, args),
    answerDialog: (dialogId, answer) => answerThreadDialog(threadId, dialogId, answer),
    injectContext: (text) => injectThreadContext(threadId, text),
    pin: (pinned) => pinThread(threadId, pinned),
    archive: (archived) => archiveThread(threadId, archived),
  }
}

/** Hold `threadId` live while mounted. `summary` is null until the first read answers. */
export function useThread(threadId: string) {
  const live = liveThread(threadId)
  useEffect(() => live.attach(), [live])
  const state = useSyncExternalStore(live.store.subscribe, live.store.get, live.store.get)
  const actions = useMemo(() => threadActions(threadId), [threadId])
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
