// Sends a thread's messages, each as what its turn allows, and holds those the engine could not take yet, and a compaction asked
// for during a turn, until they can go out.
// - Held: a message an outdated engine refused, a prompt that got no answer, every message after a held one failed to go out, and a
//   prompt while any is held
// - Order: oldest first, one per ended turn
// - Lifetime: they go out also while no view of the thread is open. After a reload, a held message and a prompt that was on its way
//   wait again, without images, once a view of the thread opens; those without text and compactions are lost
// - Retry: every `RETRY_MS` while the engine is outdated or a service is unreachable; after any other failure at the next turn end
//   that is no failed turn
import { useCallback, useEffect, useMemo, useSyncExternalStore } from "react"
import { ApiError, runThreadCommand, sendToThread, liveThread, type LiveThreadState, type OutgoingImage, type SendMode, type TakenBackMessage } from "@/lib/client"
import { isTurnInProgress } from "@/lib/domain/threads"
import { readStorageOrMemory, writeStorageOrMemory } from "@/lib/storage"
import { createStore, type Store } from "@/lib/store"
import { describeError } from "@/lib/utils"

/** What a message does while a turn runs. */
type QueueMode = Exclude<SendMode, "prompt">

const RETRY_MS = 10_000
/** Bad gateway, service unavailable, gateway timeout: a service behind the backend was away. */
const UNREACHABLE_STATUSES = [502, 503, 504]

/** Whether a send failed only because the engine must be replaced first. */
function isEngineOutdated(reason: unknown): reason is ApiError {
  return reason instanceof ApiError && reason.code === "engine_outdated"
}

/** Whether a send got no answer from the engine: it may have arrived or not. */
function isUnreachable(reason: unknown): boolean {
  if (reason instanceof ApiError) return UNREACHABLE_STATUSES.includes(reason.status) && !isEngineOutdated(reason)
  return reason instanceof TypeError // fetch's network failure
}

/** Whether a prompt was refused because a turn runs, which may have started just before the browser heard of it. */
function isTurnRunningRefusal(reason: unknown): boolean {
  return reason instanceof ApiError && reason.code === "running"
}

interface SendCallbacks {
  /** Runs when a prompt's text is stored here for a reload: a draft that also keeps it would bring it back twice. */
  onStored?: () => void
  /** Runs once the engine has the message, for a held one possibly long after `send` resolved. Never runs for one taken back,
   * nor after a reload. */
  onArrived?: () => void
}

interface HeldFollowUps {
  /** The held texts, oldest first. */
  texts: string[]
  /** Why the oldest text did not go out and whether it is repeated, as shown to the user; null when no send failed. */
  waiting: string | null
  /** A held message is on its way: `takeBack` cannot return it. */
  isSending: boolean
  /** Start a turn with the message, during one send it as `queueMode`; or hold it when it must wait. Any other failure rejects. */
  send: (text: string, images: OutgoingImage[], queueMode: QueueMode, callbacks?: SendCallbacks) => Promise<void>
  /** Hand every unsent message back, oldest first, and forget it. One in flight that then fails is listed, but not sent again. */
  takeBack: () => TakenBackMessage[]
}

interface HeldFollowUp {
  text: string
  images: OutgoingImage[]
  /** Sent with every attempt: the engine takes a key only once. */
  key: string
  /** An attempt got no answer: the message may have arrived. */
  isUncertain: boolean
  /** The last attempt was refused for good. */
  isRefused: boolean
  onArrived?: () => void
}

interface QueueState {
  held: HeldFollowUp[]
  /** The one being sent, no longer in `held`. */
  sending: HeldFollowUp | null
  waiting: string | null
  /** The one whose send failed after `takeBack` was called: only listed, nothing waits behind it. */
  stopped: { message: HeldFollowUp; reason: string } | null
}

interface FollowUpQueue extends Pick<HeldFollowUps, "send" | "takeBack"> {
  store: Store<QueueState>
  /** Start sending what an earlier page left unsent. */
  resume: () => void
}

/** An unsent message as the device keeps it; images would fill the browser's storage. */
interface StoredFollowUp {
  text: string
  key: string
  hasImages: boolean
  /** The user stopped it while it was on its way: it is not sent again. */
  isStopped: boolean
}

const storageKey = (threadId: string) => `held-follow-ups:${threadId}`

function readStored(threadId: string): StoredFollowUp[] {
  const stored = readStorageOrMemory(storageKey(threadId))
  return stored === null ? [] : JSON.parse(stored) as StoredFollowUp[]
}

function writeStored(threadId: string, messages: StoredFollowUp[]) {
  writeStorageOrMemory(storageKey(threadId), messages.length > 0 ? JSON.stringify(messages) : null)
}

/** What an earlier page left unsent. Any of it may have arrived, as that page may have been closed during a send. */
function restoredState(threadId: string): QueueState {
  const stored = readStored(threadId)
  const restore = ({ text, key }: StoredFollowUp): HeldFollowUp => ({ text, key, images: [], isUncertain: true, isRefused: false })
  const lossNotice = stored.some(({ hasImages }) => hasImages) ? " Its images were lost." : ""
  const held = stored.filter(({ isStopped }) => !isStopped).map(restore)
  const stopped = stored.find(({ isStopped }) => isStopped)
  return {
    held,
    sending: null,
    waiting: held.length > 0 ? `The page was reloaded. Your message is sent again automatically.${lossNotice}` : null,
    stopped: stopped ? { message: restore(stopped), reason: `You stopped your message. It is not sent again.${lossNotice}` } : null,
  }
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
  const store = createStore<QueueState>(restoredState(threadId))
  const live = liveThread(threadId)
  let revisionAtLastSend: number | null = null
  let isSendStopped = false
  let takeBackCount = 0
  let retryTimer: ReturnType<typeof setTimeout> | undefined
  let release: (() => void) | null = null
  let unsubscribe: (() => void) | null = null

  const update = (change: Partial<QueueState>) => store.set({ ...store.get(), ...change })

  const keepStored = ({ text, key, images }: HeldFollowUp) => {
    const stored = readStored(threadId)
    const isStored = stored.some((other) => other.key === key)
    if (text && !isStored) writeStored(threadId, [...stored, { text, key, hasImages: images.length > 0, isStopped: false }])
  }

  const forgetStored = (...messages: HeldFollowUp[]) => {
    const keys = messages.map(({ key }) => key)
    writeStored(threadId, readStored(threadId).filter(({ key }) => !keys.includes(key)))
  }

  const markStopped = ({ key }: HeldFollowUp) => {
    writeStored(threadId, readStored(threadId).map((stored) => stored.key === key ? { ...stored, isStopped: true } : stored))
  }

  /** The held messages that no other browser tab has sent or taken back meanwhile. */
  const stillHeld = () => {
    const waitingKeys = readStored(threadId).filter(({ isStopped }) => !isStopped).map(({ key }) => key)
    return store.get().held.filter(({ text, key }) => !text || waitingKeys.includes(key))
  }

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
    if (store.get().sending) return // the end of that send goes on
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
    update({ held: [{ ...failed, isUncertain, isRefused: !isRepeated }, ...store.get().held], sending: null, waiting })
    if (isRepeated) scheduleRetry()
  }

  const setAside = (message: HeldFollowUp, reason: unknown) => {
    update({ sending: null, waiting: null, stopped: { message, reason: failureNotice(reason, "is not sent again") } })
    // The stopped turn may never have started: then no turn end releases the messages held since
    scheduleRetry()
  }

  const sendNext = () => {
    const [next, ...rest] = stillHeld()
    clearTimeout(retryTimer)
    if (!next) {
      update({ held: [], waiting: null })
      return stopWatching()
    }
    isSendStopped = false
    revisionAtLastSend = live.store.get().revision
    update({ held: rest, sending: next })
    sendToThread(threadId, next.text, next.images, "prompt", next.key)
      .then(() => {
        forgetStored(next)
        update({ sending: null, waiting: null })
        next.onArrived?.()
        // Its turn may have ended before this repeat: then no turn end releases the next one, nor ever an uncertain one
        if (next.isUncertain || store.get().held.at(0)?.isUncertain) scheduleRetry()
      }, (reason: unknown) => isSendStopped ? setAside(next, reason) : putBack(next, reason))
      .finally(() => {
        if (store.get().held.length === 0) stopWatching()
        else sendNextIfTurnEnded() // a turn that ended during the send
      })
  }

  const sendNextIfTurnEnded = () => {
    const state = live.store.get()
    const { held, sending } = store.get()
    // The revision moves with every ended turn and reload, so a turn that began and ended within one update counts too
    const hasTurnEndedSinceLastSend = isTurnOver(state) && state.revision !== revisionAtLastSend
    // One that may have arrived waits for its retry: an interrupt fails the send and ends the turn before it calls `takeBack`
    if (sending || held.length === 0 || held[0].isUncertain || !hasTurnEndedSinceLastSend) return
    // A refused prompt starts and fails a turn of its own, which must not send it again
    if (held[0].isRefused && state.thread.transcript.status === "failed") return
    sendNext()
  }

  const startWatching = () => {
    if (release) return
    release = live.attach()
    unsubscribe = live.store.subscribe(sendNextIfTurnEnded)
  }

  const resume = () => {
    if (release || store.get().held.length === 0) return
    startWatching()
    scheduleRetry()
  }

  const hold = (message: HeldFollowUp) => {
    keepStored(message)
    update({ held: [...store.get().held, message] })
    startWatching()
    sendNextIfTurnEnded()
  }

  const holdUnanswered = (message: HeldFollowUp, reason: unknown) => {
    hold({ ...message, isUncertain: true })
    update({ waiting: failureNotice(reason, "is sent again automatically") })
    scheduleRetry()
  }

  const sendAs = async (mode: SendMode, message: HeldFollowUp, queueMode: QueueMode, onStored?: () => void): Promise<void> => {
    const { held, waiting } = store.get()
    const isPrompt = mode === "prompt"
    const wouldOvertake = waiting !== null || (isPrompt && held.length > 0)
    if (wouldOvertake) return hold(message)
    const takeBackCountBefore = takeBackCount
    // Only a prompt carries its key, so only a prompt may be sent again after a reload
    if (isPrompt) {
      keepStored(message)
      onStored?.()
    }
    try {
      await sendToThread(threadId, message.text, message.images, mode, isPrompt ? message.key : undefined)
      forgetStored(message)
    } catch (reason) {
      const isStopped = takeBackCount !== takeBackCountBefore
      if (!isStopped && isEngineOutdated(reason)) return hold(message)
      if (!isStopped && isPrompt && isUnreachable(reason)) return holdUnanswered(message, reason)
      forgetStored(message)
      if (!isStopped && isPrompt && isTurnRunningRefusal(reason)) return sendAs(queueMode, message, queueMode)
      throw reason
    }
    message.onArrived?.()
  }

  const send: HeldFollowUps["send"] = (text, images, queueMode, { onStored, onArrived } = {}) => {
    const mode = isTurnInProgress(live.store.get().thread.transcript.status) ? queueMode : "prompt"
    const message = { text, images, key: crypto.randomUUID(), isUncertain: false, isRefused: false, onArrived }
    return sendAs(mode, message, queueMode, onStored)
  }

  return {
    store,
    resume,
    send,
    takeBack: () => {
      const { sending, waiting, stopped } = store.get()
      const held = stillHeld()
      takeBackCount += 1
      isSendStopped = sending !== null
      // The notice stays with a text in flight: a refusal lists it again
      update({ held: [], waiting: sending ? waiting : null, stopped: null })
      if (!sending) stopWatching()
      const unsent = stopped ? [stopped.message, ...held] : held
      if (sending) markStopped(sending)
      forgetStored(...unsent)
      return unsent.map(({ text, images }) => ({ text, images }))
    },
  }
}

/** The thread's `send`, for a caller that shows nothing of what is held. */
export function followUpSender(threadId: string): HeldFollowUps["send"] {
  return followUpQueue(threadId).send
}

/** What drops each thread's pending compaction. */
const pendingCompactions = new Map<string, () => void>()
const failedCompactions = createStore<ReadonlyMap<string, unknown>>(new Map())

function setFailedCompaction(threadId: string, reason?: unknown) {
  const failed = new Map(failedCompactions.get())
  if (reason === undefined) failed.delete(threadId)
  else failed.set(threadId, reason)
  failedCompactions.set(failed)
}

/** Compact the thread once no turn is in progress, as compacting aborts one. A later call replaces one still waiting. */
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

/** Why the last `compactAfterTurn` of the thread failed, undefined when it did not. */
export function useFailedCompaction(threadId: string): [reason: unknown, forget: () => void] {
  const failed = useSyncExternalStore(failedCompactions.subscribe, failedCompactions.get, failedCompactions.get)
  return [failed.get(threadId), useCallback(() => setFailedCompaction(threadId), [threadId])]
}

/** The thread's held follow-ups, shared by every view of the thread. */
export function useThreadFollowUps(threadId: string): HeldFollowUps {
  const queue = followUpQueue(threadId)
  const { held, sending, waiting, stopped } = useSyncExternalStore(queue.store.subscribe, queue.store.get, queue.store.get)
  useEffect(() => queue.resume(), [queue])
  return useMemo(() => {
    const queued = waiting !== null && sending ? [sending, ...held] : held
    const listed = stopped ? [stopped.message, ...queued] : queued
    return { texts: listed.map((followUp) => followUp.text), waiting: stopped?.reason ?? waiting, isSending: sending !== null, send: queue.send, takeBack: queue.takeBack }
  }, [held, sending, waiting, stopped, queue])
}
