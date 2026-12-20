// The Pi tab's turn actions on a thread (contracts thread-tab-parts, pi-tab-threads "Edit turn"): fork and edit.
// - Fork branches a new thread at the turn's checkpoint and opens it in the tab's place
// - Edit rewinds to the checkpoint before the edited turn, restoring files, then sends the edited text; a prompt before
//   the first checkpoint has nothing to rewind to, so a new thread in the same folder and on the same model gets the text
// - An edit re-sends the prompt's images: the thread holds them as image URLs, read here and sent again as data
// - Each handler rejects with an Error carrying the Pi tab's turn-error wording; the thread view shows it as its error notice
// - Reads the transcript and summary of the live thread `ThreadView` holds, at call time, so the hook never re-renders
import { useMemo } from "react"
import { ApiError, sendToThread } from "@/lib/backend/api"
import { blobToDataUrl } from "@/lib/utils"
import { liveThread } from "@/features/threads/liveThread"
import { createThread } from "@/features/threads/threadLists"
import { useThreadActions, type ThreadActions } from "@/features/threads/useThread"
import type { CheckpointId, OutgoingImage, ThreadImage, ThreadItem } from "@/features/threads/types"
import type { ThreadTurnActions, UserItem } from "./ThreadTranscript"

const CONFLICT_STATUS = 409

function turnErrorMessage(reason: unknown): string {
  const isRunning = reason instanceof ApiError && reason.status === CONFLICT_STATUS && reason.code === "running"
  if (isRunning) return "Wait for the run to finish"
  return reason instanceof Error ? reason.message : String(reason)
}

/** Run `action`, rejecting with the turn-error wording on failure. */
async function asTurnAction(action: () => Promise<void>): Promise<void> {
  try {
    await action()
  } catch (reason) {
    throw new Error(turnErrorMessage(reason), { cause: reason })
  }
}

/** `image` read from its URL (the one the transcript shows it from) as the data a send takes. */
async function outgoingImage(image: ThreadImage): Promise<OutgoingImage> {
  const response = await fetch(image.url, { credentials: "include" })
  if (!response.ok) throw new Error(`Could not read the prompt's image (${response.status})`)
  const dataUrl = await blobToDataUrl(await response.blob())
  return { mimeType: image.mimeType, data: dataUrl.slice(dataUrl.indexOf(",") + 1) }
}

/** The checkpoint of the last item before `prompt`: rewinding to it drops `prompt`'s turn and every later one. */
export function checkpointBefore(items: ThreadItem[], prompt: UserItem): CheckpointId | null {
  const promptIndex = items.findIndex((item) => item.itemId === prompt.itemId)
  if (promptIndex < 0) throw new Error("The edited turn is no longer in the thread")
  return items.slice(0, promptIndex).findLast((item) => item.checkpointId !== undefined)?.checkpointId ?? null
}

function turnActions(threadId: string, actions: ThreadActions, openThread: (threadId: string) => void) {
  const live = liveThread(threadId)

  const restartWith = async (text: string, images: OutgoingImage[]) => {
    const summary = live.store.get().summary
    if (!summary) throw new Error("The thread is not loaded yet")
    const created = await createThread({ cwd: summary.cwd, model: summary.model })
    await sendToThread(created.threadId, text, images, "prompt")
    openThread(created.threadId)
  }

  return {
    onFork: (checkpointId: CheckpointId) => asTurnAction(async () => {
      const forked = await actions.fork(checkpointId)
      openThread(forked.threadId)
    }),
    onEdit: (prompt: UserItem, text: string) => asTurnAction(async () => {
      const checkpointId = checkpointBefore(live.store.get().thread.transcript.items, prompt)
      // Read before the rewind: it may drop the images along with the turn
      const images = await Promise.all(prompt.images.map(outgoingImage))
      if (checkpointId === null) return restartWith(text, images)
      await actions.rewind(checkpointId, true)
      await actions.send(text, images)
    }),
  } satisfies ThreadTurnActions
}

/** Fork and edit for `threadId`'s settled turns; `openThread` opens a thread in the current tab's place. */
export function useThreadTurnActions(threadId: string, openThread: (threadId: string) => void): ThreadTurnActions {
  const actions = useThreadActions(threadId)
  return useMemo(() => turnActions(threadId, actions, openThread), [threadId, actions, openThread])
}
