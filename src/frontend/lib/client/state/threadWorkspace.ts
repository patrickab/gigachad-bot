// Shared values about threads' factory work: each thread's workspace with its preview, polled while a view watches it,
// the threads with unmerged work, the threads whose subagents still work, and each thread's subagents with their reports.
import type { Subagent, SubagentReport, ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"
import { readSubagentReport, readSubagentThreads, readThreadSubagents, readThreadWorkspace, readThreadWorkspaceChanges, readUnmergedThreads, type ThreadWorkspaceChanges } from "../api"
import { createResource, resourceFamily, type ResourceFamily } from "./resource"
import { KEEP_EQUAL } from "./resources"

/** The workspace and preview of each thread, by its id. A thread without a value is read by itself, held ones share a request. */
export const threadWorkspaceResource: ResourceFamily<ThreadWorkspaceState> = resourceFamily<ThreadWorkspaceState>(
  (threadId, signal) => threadWorkspaceResource(threadId).get() === undefined
    ? readThreadWorkspace(threadId, signal)
    : readWithOthers(threadId, signal),
  KEEP_EQUAL,
)

/** The backend's version of a held state. A state from an action or a read of its own has none, so the backend sends it again once. */
const versions = new WeakMap<ThreadWorkspaceState, string>()

interface PendingRead {
  threadId: string
  signal: AbortSignal
  resolve: (state: Promise<ThreadWorkspaceState>) => void
}

let pendingReads: PendingRead[] = []

/** Read the thread in one request with every other thread asked for in this task. */
function readWithOthers(threadId: string, signal: AbortSignal): Promise<ThreadWorkspaceState> {
  if (pendingReads.length === 0) queueMicrotask(sendPendingReads)
  return new Promise((resolve) => { pendingReads.push({ threadId, signal, resolve }) })
}

function sendPendingReads(): void {
  const reads = pendingReads.filter(({ signal }) => !signal.aborted)
  pendingReads = []
  if (reads.length === 0) return
  // Taken now, not when the read was asked for: an action's answer may have come in between
  const held = new Map(reads.map(({ threadId }) => [threadId, threadWorkspaceResource(threadId).get()]))
  const heldVersions = Object.fromEntries([...held].map(([threadId, state]) => [threadId, (state && versions.get(state)) ?? null]))
  const changes = readThreadWorkspaceChanges(heldVersions, abortedWithAll(reads.map(({ signal }) => signal)))
  for (const { threadId, signal, resolve } of reads) {
    resolve(changes.then((answer) => stateIn(answer, threadId, held.get(threadId), signal)))
  }
}

/** The state `answer` tells of the thread, `held` itself when it is unchanged. */
function stateIn(
  answer: ThreadWorkspaceChanges, threadId: string, held: ThreadWorkspaceState | undefined, signal: AbortSignal,
): ThreadWorkspaceState | Promise<ThreadWorkspaceState> {
  const failure = answer.failed[threadId]
  if (failure !== undefined) throw new Error(failure)
  if (answer.late.includes(threadId)) return readThreadWorkspace(threadId, signal)
  const change = answer.changed[threadId]
  if (!change) {
    if (!held) throw new Error(`No workspace state came for thread ${threadId}`)
    return held
  }
  // The resource keeps an equal value's object, so that is the one to know the version of
  const state = held && KEEP_EQUAL.same(held, change.state) ? held : change.state
  versions.set(state, change.version)
  return state
}

/** A signal that aborts once all of `signals` did. */
function abortedWithAll(signals: AbortSignal[]): AbortSignal {
  const controller = new AbortController()
  const abortWithLast = () => { if (signals.every((signal) => signal.aborted)) controller.abort() }
  signals.forEach((signal) => signal.addEventListener("abort", abortWithLast, { once: true }))
  return controller.signal
}

/** The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. */
export const unmergedThreadsResource = createResource<string[]>(
  (signal) => readUnmergedThreads(signal),
  KEEP_EQUAL,
)

/** The ids of the threads whose subagents still work. */
export const subagentThreadsResource = createResource<string[]>(
  (signal) => readSubagentThreads(signal),
  KEEP_EQUAL,
)

/** The subagents each thread started, by its id. */
export const threadSubagentsResource = resourceFamily<Subagent[]>(
  (threadId, signal) => readThreadSubagents(threadId, signal),
  KEEP_EQUAL,
)

/** The whole report of a completed subagent, by `<thread id>/<subagent id>`. */
export const subagentReportResource = resourceFamily<SubagentReport>((key, signal) => {
  const [threadId = "", subagentId = ""] = key.split("/")
  return readSubagentReport(threadId, subagentId, signal)
})

/** How long an archive waits for a fresh answer before it goes by the last one. */
const UNMERGED_CHECK_MS = 3_000

/** Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer counts, false without one. */
export async function holdsUnmergedWork(threadId: string): Promise<boolean> {
  const answer = await readUnmergedThreads(AbortSignal.timeout(UNMERGED_CHECK_MS), threadId).catch(() => null)
  const held = unmergedThreadsResource.get()
  if (answer === null) return held?.includes(threadId) ?? false
  const isUnmerged = answer.includes(threadId)
  // The held list takes the fresh answer, so what marks unmerged threads agrees with the question asked
  if (held && held.includes(threadId) !== isUnmerged) {
    unmergedThreadsResource.set(isUnmerged ? [...held, threadId] : held.filter((other) => other !== threadId))
  }
  return isUnmerged
}

/** The thread's workspace, read anew within the same limit; null without one and after a failed or slow read. */
export async function readWorkspaceBeforeRemoval(threadId: string): Promise<ThreadWorkspace | null> {
  const state = await readThreadWorkspace(threadId, AbortSignal.timeout(UNMERGED_CHECK_MS)).catch(() => null)
  return state?.workspace ?? null
}

const BEAT_MS = 2_000
const BEATS_PER_SLOW_READ = 5

/** Whether something is under way in the thread's work that ends without the user acting. */
function isUnderWay({ workspace, preview }: ThreadWorkspaceState): boolean {
  if (!workspace) return false
  if (workspace.full_run?.state === "running" || workspace.review_rounds.some((round) => round.is_summarizing)) return true
  if (workspace.state === "landed" || workspace.state === "released") return false
  const isActionUnderWay = workspace.state === "landing" || workspace.state === "reviewing" || workspace.follow_up !== null
  return isActionUnderWay || preview?.state === "starting"
}

interface Poll {
  watchers: number
  unsubscribe: () => void
}

const polls = new Map<string, Poll>()
let beatTimer: ReturnType<typeof setInterval> | undefined
let beatCount = 0

/** Read the watched threads due now: one with something under way on each beat, the others on every slow one. */
function readDueThreads(): void {
  beatCount += 1
  const isSlowBeat = beatCount % BEATS_PER_SLOW_READ === 0
  for (const threadId of polls.keys()) {
    const resource = threadWorkspaceResource(threadId)
    const state = resource.get()
    // Only the user acting gives a thread a workspace, but the next message replaces an ended one
    const canChange = state === undefined || state.workspace !== null
    const isDue = canChange && (isSlowBeat || (state !== undefined && isUnderWay(state)))
    if (isDue) resource.reread()
  }
}

function startPoll(threadId: string): Poll {
  if (polls.size === 0) {
    beatCount = 0
    beatTimer = setInterval(readDueThreads, BEAT_MS)
  }
  // Subscribed, because `invalidate` forgets a value without a subscriber
  const poll = { watchers: 0, unsubscribe: threadWorkspaceResource(threadId).subscribe(() => {}) }
  polls.set(threadId, poll)
  return poll
}

function stopPoll(threadId: string, poll: Poll): void {
  poll.unsubscribe()
  polls.delete(threadId)
  if (polls.size === 0) clearInterval(beatTimer)
}

/** Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch. */
export function watchThreadWorkspace(threadId: string): () => void {
  const poll = polls.get(threadId) ?? startPoll(threadId)
  poll.watchers += 1
  const resource = threadWorkspaceResource(threadId)
  // A workspace may have been created after a read under way began, and the poll rests once that answers none
  resource.invalidate()
  resource.reread()
  let isWatching = true
  return () => {
    if (!isWatching) return
    isWatching = false
    poll.watchers -= 1
    if (poll.watchers === 0) stopPoll(threadId, poll)
  }
}
