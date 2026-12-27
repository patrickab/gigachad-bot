// Messages the engine could not take (it must be replaced first, or was unreachable), held by the browser: each is sent as
// a `prompt` once a turn ends, one per turn, oldest first. `features/pi`'s `ThreadView` and the phone's `ThreadConversation`
// send through `send`. Steers and follow-ups the engine took wait in its own queue (`PendingMessages`).
// - `send` holds a message while a held one waits, so none overtakes it, and when the engine is outdated
// - Held per thread at module level, not per view: they survive a tab switch while the page stays open and still go out
//   while no view of the thread is mounted; a thread with held follow-ups is kept live (`liveThread`) until they are gone
// - A turn has ended when the loaded thread is idle or failed and its `revision` moved since the last send (bumped by
//   every applied `turn.ended` and every reload), so a prompt whose turn ends within one event batch still counts;
//   the revision of the last send is forgotten when the queue lets the thread go, as its revisions restart then
// - Never sent while the thread runs or waits on a dialog; a failed send puts the text back in front, `waiting` says why
// - Repeated every `RETRY_MS` until it goes out: a send refused `engine_outdated` (the engine must be replaced first,
//   which happens once no session runs) and one that failed while a service was unreachable
//   - The latter may have arrived all the same: it is repeated only once the thread's items show that it did not
// - Any other failure is final: the text waits for the next turn end or for `takeBack`
// - `compactAfterTurn` holds a `/compact` the same way: it runs once no turn is in progress, with or without a view. A
//   failure waits for the next view of the thread (`useFailedCompaction`)
// - `takeBack` returns the unsent messages, text and images, and forgets them (an interrupt puts them into the composer)
import { useCallback, useMemo, useSyncExternalStore } from "react"
import { ApiError, fetchThreadItems, runThreadCommand, sendToThread, liveThread, type LiveThreadState, type OutgoingImage, type SendMode, type TakenBackMessage } from "@/lib/client"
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
  /** The thread's loaded items before the first attempt to send it. */
  known?: {
    itemIds: ReadonlySet<string>
    /** The first of them, null when no earlier ones were left out. */
    since: string | null
  }
  /** The last attempt may have arrived: not to be sent again before the thread's items were checked. */
  isUncertain?: boolean
}

interface QueueState {
  held: HeldFollowUp[]
  /** The one being sent, no longer in `held`. */
  sending: HeldFollowUp | null
  waiting: string | null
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

/** Whether a user message with the follow-up's text joined the thread since its first attempt. */
async function isInThread(threadId: string, { text, known }: HeldFollowUp): Promise<boolean> {
  // From the first known item on: the newest page alone can miss the message, and an older one with the same text is not it
  const { items } = await fetchThreadItems(threadId, known?.since ? { since: known.since } : { whole: true })
  return items.some((item) => item.type === "user" && !known?.itemIds.has(item.id)
    && item.content.some((part) => part.type === "text" && part.text.includes(text)))
}

function createFollowUpQueue(threadId: string): FollowUpQueue {
  const store = createStore<QueueState>({ held: [], sending: null, waiting: null })
  const live = liveThread(threadId)
  let revisionAtLastSend: number | null = null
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
    retryTimer = setTimeout(() => void retry(), RETRY_MS)
  }

  const retry = async () => {
    const next = store.get().held.at(0)
    if (next?.isUncertain) {
      const hasArrived = await isInThread(threadId, next).catch(() => null)
      const { held } = store.get()
      if (held.at(0) !== next) return // taken back meanwhile
      if (hasArrived === null) return scheduleRetry()
      const rest = held.slice(1)
      if (hasArrived) {
        update({ held: rest, waiting: null })
        if (rest.length === 0) stopWatching()
        else sendNextIfTurnEnded()
        return
      }
      update({ held: [{ ...next, isUncertain: false }, ...rest] })
    }
    revisionAtLastSend = null
    sendNextIfTurnEnded()
  }

  const putBack = (failed: HeldFollowUp, reason: unknown) => {
    const isUncertain = isUnreachable(reason)
    const isRepeated = isUncertain || isEngineOutdated(reason)
    const waiting = `${describeError(reason).replace(/\.$/, "")}. Your message ${isRepeated ? "is sent again automatically" : "was not sent"}.`
    store.set({ held: [{ ...failed, isUncertain }, ...store.get().held], sending: null, waiting })
    if (isRepeated) scheduleRetry()
  }

  const sendNextIfTurnEnded = () => {
    const state = live.store.get()
    const { held, sending } = store.get()
    const hasTurnEndedSinceLastSend = isTurnOver(state) && state.revision !== revisionAtLastSend
    if (sending || held.length === 0 || held[0].isUncertain || !hasTurnEndedSinceLastSend) return
    const [first, ...rest] = held
    const { transcript, earlier } = state.thread
    const known = first.known ?? { itemIds: new Set(transcript.items.map(({ itemId }) => itemId)), since: earlier?.before ?? null }
    const next = { ...first, known }
    clearTimeout(retryTimer)
    revisionAtLastSend = state.revision
    update({ held: rest, sending: next })
    sendToThread(threadId, next.text, next.images, "prompt")
      .then(() => update({ sending: null, waiting: null }), (reason: unknown) => putBack(next, reason))
      .finally(() => {
        if (store.get().held.length === 0) stopWatching()
      })
  }

  const startWatching = () => {
    if (release) return
    release = live.attach()
    unsubscribe = live.store.subscribe(sendNextIfTurnEnded)
  }

  const hold = (text: string, images: OutgoingImage[]) => {
    update({ held: [...store.get().held, { text, images }] })
    startWatching()
    sendNextIfTurnEnded()
  }

  const send: HeldFollowUps["send"] = async (text, images, mode) => {
    if (store.get().waiting === null) {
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
      const { held, sending, waiting } = store.get()
      // The notice stays with a text in flight: a refusal lists it again
      update({ held: [], waiting: sending ? waiting : null })
      if (!sending) stopWatching()
      return held.map(({ text, images }) => ({ text, images }))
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
  const { held, sending, waiting } = useSyncExternalStore(queue.store.subscribe, queue.store.get, queue.store.get)
  return useMemo(() => {
    const listed = waiting !== null && sending ? [sending, ...held] : held
    return { texts: listed.map((followUp) => followUp.text), waiting, isSending: sending !== null, send: queue.send, takeBack: queue.takeBack }
  }, [held, sending, waiting, queue])
}
