// The Pi tab's turn actions on a thread (contracts thread-tab-parts, pi-tab-threads, thread-features-seams): fork, edit, delete.
// - Fork branches a new thread at the turn's checkpoint and opens it in the tab's place
// - Edit and delete remove the prompt's engine turn and every later one (`removeTurn`): delete keeps the workspace files,
//   edit restores them, then sends the edited text, so even the first turn is edited in place
// - Edit restores files only when the harness has `fileRestore` (absent on the Pi engine, which rejects a restore); without
//   it the edit keeps the workspace files like delete
// - Edit and delete are offered only when the thread's harness has `checkpoints` (`useThreadCapabilities`), never by harness name
// - An edit re-sends the prompt's images: the thread holds them as image URLs, read here and sent again as data
// - Each handler rejects with an Error carrying the Pi tab's turn-error wording; the thread view shows it as its error notice
import { useMemo } from "react"
import { ApiError, fetchBytes, type CheckpointId, type OutgoingImage, type ThreadImage } from "@/lib/client"
import type { Capability } from "@/lib/domain/threads"
import { blobToDataUrl } from "@/lib/utils"
import { useThreadActions, useThreadCapabilities, type ThreadActions } from "@/features/threads/useThread"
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
  const imageBytes = await fetchBytes(image.url, { credentials: "include" }).catch((cause: unknown) => {
    if (cause instanceof ApiError) throw new Error(`Could not read the prompt's image (${cause.status})`, { cause })
    throw cause
  })
  const dataUrl = await blobToDataUrl(imageBytes)
  return { mimeType: image.mimeType, data: dataUrl.slice(dataUrl.indexOf(",") + 1) }
}

/** The engine turn `prompt` opened; a prompt without one (a UI part, a legacy item) cannot be removed. */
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
      // Read before the removal: it drops the images along with the turn
      const images = await Promise.all(prompt.images.map(outgoingImage))
      await actions.removeTurn(turnOf(prompt), { restoreFiles: capabilities.has("fileRestore") })
      await actions.send(text, images)
    }),
    onDelete: (prompt) => asTurnAction(async () => {
      await actions.removeTurn(turnOf(prompt), { restoreFiles: false })
    }),
  }
}

/** Fork, edit and delete for `threadId`'s settled turns; `openThread` opens a thread in the current tab's place. */
export function useThreadTurnActions(threadId: string, openThread: (threadId: string) => void): ThreadTurnActions {
  const actions = useThreadActions(threadId)
  const capabilities = useThreadCapabilities(threadId)
  return useMemo(() => turnActions(actions, openThread, capabilities), [actions, openThread, capabilities])
}
