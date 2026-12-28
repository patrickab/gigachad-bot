// Messages the engine could not take (it must be replaced first, or was unreachable), held by the browser: each is sent as
// a `prompt` once a turn ends, one per turn, oldest first. `features/pi`'s `ThreadView` and the phone's `ThreadConversation`
// send through `send`. Steers and follow-ups the engine took wait in its own queue (`PendingMessages`).
// - `send` holds a message when the engine is outdated, once sending a held one failed, and a prompt while any is held
// - Held per thread at module level, not per view: they survive a tab switch while the page stays open and still go out
//   while no view of the thread is mounted; a thread with held follow-ups is kept live (`liveThread`) until they are gone
// - A turn has ended when the loaded thread is idle or failed and its `revision` moved since the last send (bumped by
//   every applied `turn.ended` and every reload), so a prompt whose turn ends within one event batch still counts;
//   the revision of the last send is forgotten when the queue lets the thread go, as its revisions restart then
// - Each has a key of its own, sent with every attempt: the engine takes a key once (contract thread-send-once)
// - Not sent while the thread runs or waits on a dialog, except to repeat one that may have arrived: the engine refuses it
//   when it did not. A failed send puts the text back in front, `waiting` says why
// - Repeated every `RETRY_MS` until it goes out: a send refused `engine_outdated` (the engine must be replaced first,
//   which happens once no session runs) and one that failed while a service was unreachable
// - Any other failure is final: the text waits for the next turn end or for `takeBack`
// - `compactAfterTurn` holds a `/compact` the same way: it runs once no turn is in progress, with or without a view. A
//   failure waits for the next view of the thread (`useFailedCompaction`)
// - `takeBack` returns the unsent messages, text and images, and forgets them (an interrupt puts them into the composer).
//   One in flight then cannot be returned: if its send fails, it is listed until taken back and never sent again by itself
import { useCallback, useMemo, useSyncExternalStore } from "react"
import { ApiError, runThreadCommand, sendToThread, liveThread, type LiveThreadState, type OutgoingImage, type SendMode, type TakenBackMessage } from "@/lib/client"
import { isTurnInProgress } from "@/lib/domain/threads"
import { createStore, type Store } from "@/lib/store"
import { describeError } from "@/lib/utils"

const RETRY_MS = 10_000
/** Bad gateway, service unavailable, gateway timeout: a service behind the backend was away. */
const UNREACHABLE_STATUSES = [502, 503, 504]

/** Whether a send failed only because the engine must be replaced first: hold the message, it goes out afterwards. */
function isEngineOutdated(reason: unknown): reason is ApiError {
  return reason instanceof ApiError && reason.code === "engine_outdated"
}

/** Whether a send got no answer from the engine: it may have arrived or not. */
function isUnreachable(reason: unknown): boolean {
  if (reason instanceof ApiError) return UNREACHABLE_STATUSES.includes(reason.status) && !isEngineOutdated(reason)
  return reason instanceof TypeError // fetch's network failure
}

/** Messages the engine could not take yet, listed above the composer and sent once it can. */
interface HeldFollowUps {
  /** The held texts, oldest first. */
  texts: string[]
  /** Why the oldest text did not go out and whether it is repeated, as shown to the user; null when no send failed. */
  waiting: string | null
  /** A send is in flight: `takeBack` cannot return its message. */
  isSending: boolean
  /** Send the message, or hold it when it must wait; any other failure rejects. */
  send: (text: string, images: OutgoingImage[], mode: SendMode) => Promise<void>
  /** Hand every unsent message back, oldest first, and forget it. */
  takeBack: () => TakenBackMessage[]
}

interface HeldFollowUp {
  text: string
  images: OutgoingImage[]
  /** Its id for the engine, the same in every attempt. */
  key: string
  /** An attempt got no answer: the message may have arrived. */
  isUncertain: boolean
}

interface QueueState {
  held: HeldFollowUp[]
  /** The one being sent, no longer in `held`. */
  sending: HeldFollowUp | null
  waiting: string | null
  /** The one whose send failed after `takeBack` was called: only listed, and nothing waits behind it. */
  stopped: { message: HeldFollowUp; reason: string } | null
}

interface FollowUpQueue extends Pick<HeldFollowUps, "send" | "takeBack"> {
  store: Store<QueueState>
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

function failureNotice(reason: unknown, consequence: string): string {
  return `${describeError(reason).replace(/\.$/, "")}. Your message ${consequence}.`
}

function createFollowUpQueue(threadId: string): FollowUpQueue {
  const store = createStore<QueueState>({ held: [], sending: null, waiting: null, stopped: null })
  const live = liveThread(threadId)
  let revisionAtLastSend: number | null = null
  let isSendStopped = false
  let retryTimer: ReturnType<typeof setTimeout> | undefined
  let release: (() => void) | null = null
  let unsubscribe: (() => void) | null = null

  const update = (change: Partial<QueueState>) => store.set({ ...store.get(), ...change })

  const stopWatching = () => {
    clearTimeout(retryTimer)
    unsubscribe?.()
    release?.()
    unsubscribe = null
    release = null
    // A released thread restarts its revisions on the next attach: an old send's revision must not match them
    revisionAtLastSend = null
  }

  const scheduleRetry = () => {
    clearTimeout(retryTimer)
    retryTimer = setTimeout(retry, RETRY_MS)
  }

  const retry = () => {
    if (store.get().held.at(0)?.isUncertain) return sendNext()
    revisionAtLastSend = null
    sendNextIfTurnEnded()
  }

  const putBack = (failed: HeldFollowUp, reason: unknown) => {
    const isOutdated = isEngineOutdated(reason)
    const isRepeated = isOutdated || isUnreachable(reason)
    // An outdated engine cannot tell whether an earlier attempt arrived
    const isUncertain = isUnreachable(reason) || (isOutdated && failed.isUncertain)
    const waiting = failureNotice(reason, isRepeated ? "is sent again automatically" : "was not sent")
    update({ held: [{ ...failed, isUncertain }, ...store.get().held], sending: null, waiting })
    if (isRepeated) scheduleRetry()
  }

  const setAside = (message: HeldFollowUp, reason: unknown) => {
    update({ sending: null, waiting: null, stopped: { message, reason: failureNotice(reason, "is not sent again") } })
    // The stopped turn may never have started: then no turn end releases the messages held since
    scheduleRetry()
  }

  const sendNext = () => {
    const [next, ...rest] = store.get().held
    clearTimeout(retryTimer)
    isSendStopped = false
    revisionAtLastSend = live.store.get().revision
    update({ held: rest, sending: next })
    sendToThread(threadId, next.text, next.images, "prompt", next.key)
      .then(() => {
        update({ sending: null, waiting: null })
        // Its turn may have ended before this repeat: then no turn end releases the next one
        if (next.isUncertain) scheduleRetry()
      }, (reason: unknown) => isSendStopped ? setAside(next, reason) : putBack(next, reason))
      .finally(() => {
        if (store.get().held.length === 0) stopWatching()
        else sendNextIfTurnEnded() // a turn that ended during the send
      })
  }

  const sendNextIfTurnEnded = () => {
    const state = live.store.get()
    const { held, sending } = store.get()
    const hasTurnEndedSinceLastSend = isTurnOver(state) && state.revision !== revisionAtLastSend
    // One that may have arrived waits for its retry: an interrupt fails the send and ends the turn before it calls `takeBack`
    if (sending || held.length === 0 || held[0].isUncertain || !hasTurnEndedSinceLastSend) return
    sendNext()
  }

  const startWatching = () => {
    if (release) return
    release = live.attach()
    unsubscribe = live.store.subscribe(sendNextIfTurnEnded)
  }

  const hold = (text: string, images: OutgoingImage[]) => {
    update({ held: [...store.get().held, { text, images, key: crypto.randomUUID(), isUncertain: false }] })
    startWatching()
    sendNextIfTurnEnded()
  }

  const send: HeldFollowUps["send"] = async (text, images, mode) => {
    const { held, waiting } = store.get()
    const wouldOvertake = waiting !== null || (mode === "prompt" && held.length > 0)
    if (!wouldOvertake) {
      try {
        return await sendToThread(threadId, text, images, mode)
      } catch (reason) {
        if (!isEngineOutdated(reason)) throw reason
      }
    }
    hold(text, images)
  }

  return {
    store,
    send,
    takeBack: () => {
      const { held, sending, waiting, stopped } = store.get()
      isSendStopped = sending !== null
      // The notice stays with a text in flight: a refusal lists it again
      update({ held: [], waiting: sending ? waiting : null, stopped: null })
      if (!sending) stopWatching()
      const unsent = stopped ? [stopped.message, ...held] : held
      return unsent.map(({ text, images }) => ({ text, images }))
    },
  }
}

/** What drops the compaction a thread waits for, by thread. */
const pendingCompactions = new Map<string, () => void>()
const failedCompactions = createStore<ReadonlyMap<string, unknown>>(new Map())

function setFailedCompaction(threadId: string, reason?: unknown) {
  const failed = new Map(failedCompactions.get())
  if (reason === undefined) failed.delete(threadId)
  else failed.set(threadId, reason)
  failedCompactions.set(failed)
}

/** Compact the thread once its turn ended: at once it would abort the turn. A later call replaces one still waiting. */
export function compactAfterTurn(threadId: string, instructions: string): void {
  pendingCompactions.get(threadId)?.()
  const live = liveThread(threadId)
  const release = live.attach()
  const compactOnceIdle = () => {
    const { isLoaded, thread } = live.store.get()
    if (!isLoaded || isTurnInProgress(thread.transcript.status)) return
    drop()
    runThreadCommand(threadId, "compact", instructions).catch((reason: unknown) => setFailedCompaction(threadId, reason))
  }
  const unsubscribe = live.store.subscribe(compactOnceIdle)
  const drop = () => {
    pendingCompactions.delete(threadId)
    unsubscribe()
    release()
  }
  pendingCompactions.set(threadId, drop)
  compactOnceIdle()
}

/** Why the thread's held compaction failed, undefined when none did, and what forgets it once shown. */
export function useFailedCompaction(threadId: string): [reason: unknown, forget: () => void] {
  const failed = useSyncExternalStore(failedCompactions.subscribe, failedCompactions.get, failedCompactions.get)
  return [failed.get(threadId), useCallback(() => setFailedCompaction(threadId), [threadId])]
}

/** The thread's held follow-ups, shared by every view of the thread. */
export function useThreadFollowUps(threadId: string): HeldFollowUps {
  const queue = followUpQueue(threadId)
  const { held, sending, waiting, stopped } = useSyncExternalStore(queue.store.subscribe, queue.store.get, queue.store.get)
  return useMemo(() => {
    const queued = waiting !== null && sending ? [sending, ...held] : held
    const listed = stopped ? [stopped.message, ...queued] : queued
    return { texts: listed.map((followUp) => followUp.text), waiting: stopped?.reason ?? waiting, isSending: sending !== null, send: queue.send, takeBack: queue.takeBack }
  }, [held, sending, waiting, stopped, queue])
}
