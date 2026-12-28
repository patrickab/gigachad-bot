// Fork and edit of a thread's settled turns, each rejecting with a message to show the user.
// - Fork opens a new thread that branches off after the turn
// - Edit removes the turn and every later one, then sends the new text with the prompt's images. It is offered only on a harness with
//   `checkpoints` and restores the workspace's files only on one with `fileRestore`
// - Each handler rejects with an Error carrying the Pi tab's turn-error wording; the thread view shows it as its error notice
import { useMemo } from "react"
import { ApiError, fetchBytes, type CheckpointId, type OutgoingImage, type ThreadImage } from "@/lib/client"
import type { Capability } from "@/lib/domain/threads"
import { blobToDataUrl, describeError } from "@/lib/utils"
import { useThreadActions, useThreadCapabilities, type ThreadActions } from "@/features/threads/useThread"
import type { ThreadTurnActions, UserItem } from "./ThreadTranscript"

const CONFLICT_STATUS = 409

function turnErrorMessage(reason: unknown): string {
  const isRunning = reason instanceof ApiError && reason.status === CONFLICT_STATUS && reason.code === "running"
  if (isRunning) return "Wait for the run to finish"
  return describeError(reason)
}

async function asTurnAction(action: () => Promise<void>): Promise<void> {
  try {
    await action()
  } catch (reason) {
    throw new Error(turnErrorMessage(reason), { cause: reason })
  }
}

async function outgoingImage(image: ThreadImage): Promise<OutgoingImage> {
  const imageBytes = await fetchBytes(image.url, { credentials: "include" }).catch((cause: unknown) => {
    if (cause instanceof ApiError) throw new Error(`Could not read the prompt's image (${cause.status})`, { cause })
    throw cause
  })
  const dataUrl = await blobToDataUrl(imageBytes)
  return { mimeType: image.mimeType, data: dataUrl.slice(dataUrl.indexOf(",") + 1) }
}

/** Throws for a prompt without a turn, e.g. a legacy item: it cannot be removed. */
function turnOf(prompt: UserItem) {
  if (prompt.turnId === undefined) throw new Error("This turn cannot be removed")
  return prompt.turnId
}

function turnActions(actions: ThreadActions, openThread: (threadId: string) => void, capabilities: ReadonlySet<Capability>): ThreadTurnActions {
  const onFork = (checkpointId: CheckpointId) => asTurnAction(async () => {
    const forked = await actions.fork(checkpointId)
    openThread(forked.threadId)
  })
  if (!capabilities.has("checkpoints")) return { onFork }

  return {
    onFork,
    onEdit: (prompt, text) => asTurnAction(async () => {
      // Read before the removal, which drops them with the turn
      const images = await Promise.all(prompt.images.map(outgoingImage))
      await actions.removeTurn(turnOf(prompt), { restoreFiles: capabilities.has("fileRestore") })
      await actions.send(text, images)
    }),
  }
}

/** `openThread` opens a thread in the current tab's place. */
export function useThreadTurnActions(threadId: string, openThread: (threadId: string) => void): ThreadTurnActions {
  const actions = useThreadActions(threadId)
  const capabilities = useThreadCapabilities(threadId)
  return useMemo(() => turnActions(actions, openThread, capabilities), [actions, openThread, capabilities])
}
