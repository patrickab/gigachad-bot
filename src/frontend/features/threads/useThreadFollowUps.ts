// Follow-ups held while an agent thread runs (contract pi-tab-threads, "Queued (follow-up) messages"): the browser holds
// them and sends each as a `prompt` once a turn ends, one per turn, oldest first. `ThreadView` takes them as `followUps`.
// - Held per thread at module level, not per view: they survive a tab switch while the page stays open and still go out
//   while no view of the thread is mounted; a thread with held follow-ups is kept live (`liveThread`) until they are gone
// - A turn has ended when the loaded thread is idle or failed and its `revision` moved since the last send (bumped by
//   every applied `turn.ended` and every reload), so a prompt whose turn ends within one event batch still counts;
//   the revision of the last send is forgotten when the queue lets the thread go, as its revisions restart then
// - Never sent while the thread runs or waits on a dialog; a failed send puts the text back in front for the next turn end
// - `takeBack` returns the unsent texts and forgets them (an interrupt puts them into the composer)
import { useMemo, useSyncExternalStore } from "react"
import { sendToThread } from "@/lib/backend/api"
import { createStore, type Store } from "@/lib/store"
import { liveThread, type LiveThreadState } from "./liveThread"
import type { OutgoingImage } from "./types"

/** The shape `ThreadView` takes as `followUps` (`features/pi` may not be imported from here). */
export interface HeldFollowUps {
  /** The held texts, oldest first. */
  texts: string[]
  hold: (text: string, images: OutgoingImage[]) => void
  /** Hand every unsent text back and forget it. */
  takeBack: () => string[]
}

interface HeldFollowUp {
  text: string
  images: OutgoingImage[]
}

interface FollowUpQueue extends Omit<HeldFollowUps, "texts"> {
  held: Store<HeldFollowUp[]>
}

const queues = new Map<string, FollowUpQueue>()

function followUpQueue(threadId: string): FollowUpQueue {
  let queue = queues.get(threadId)
  if (!queue) {
    queue = createFollowUpQueue(threadId)
    queues.set(threadId, queue)
  }
  return queue
}

function isTurnOver(state: LiveThreadState): boolean {
  const { status } = state.thread.transcript
  return state.isLoaded && (status === "idle" || status === "failed")
}

function createFollowUpQueue(threadId: string): FollowUpQueue {
  const held = createStore<HeldFollowUp[]>([])
  const live = liveThread(threadId)
  let isSending = false
  let revisionAtLastSend: number | null = null
  let release: (() => void) | null = null
  let unsubscribe: (() => void) | null = null

  const stopWatching = () => {
    unsubscribe?.()
    release?.()
    unsubscribe = null
    release = null
    // A released thread restarts its revisions on the next attach: an old send's revision must not match them
    revisionAtLastSend = null
  }

  const sendNextIfTurnEnded = () => {
    const state = live.store.get()
    const hasTurnEndedSinceLastSend = isTurnOver(state) && state.revision !== revisionAtLastSend
    if (isSending || held.get().length === 0 || !hasTurnEndedSinceLastSend) return
    const [next, ...rest] = held.get()
    isSending = true
    revisionAtLastSend = state.revision
    held.set(rest)
    sendToThread(threadId, next.text, next.images, "prompt")
      .catch(() => held.set([next, ...held.get()]))
      .finally(() => {
        isSending = false
        if (held.get().length === 0) stopWatching()
      })
  }

  const startWatching = () => {
    if (release) return
    release = live.attach()
    unsubscribe = live.store.subscribe(sendNextIfTurnEnded)
  }

  return {
    held,
    hold: (text, images) => {
      held.set([...held.get(), { text, images }])
      startWatching()
      sendNextIfTurnEnded()
    },
    takeBack: () => {
      const texts = held.get().map((followUp) => followUp.text)
      held.set([])
      if (!isSending) stopWatching()
      return texts
    },
  }
}

/** The thread's held follow-ups for `ThreadView`, shared by every view of the thread. */
export function useThreadFollowUps(threadId: string): HeldFollowUps {
  const queue = followUpQueue(threadId)
  const held = useSyncExternalStore(queue.held.subscribe, queue.held.get, queue.held.get)
  const texts = useMemo(() => held.map((followUp) => followUp.text), [held])
  return useMemo(() => ({ texts, hold: queue.hold, takeBack: queue.takeBack }), [texts, queue])
}
