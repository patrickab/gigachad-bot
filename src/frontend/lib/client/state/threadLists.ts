// The user's thread lists and the harness catalog as shared resources; React binds them in `features/threads/threadLists.ts`.
// - Lists stay live while watched: a `threads_changed` frame or a socket reopen after a drop (frames lost while down) re-reads every list
// - `createThread` and `forkListedThread` re-read the lists themselves, so a new thread shows before its frame arrives, and seed
//   its live summary, so the thread's first view shows its model before its subscription read it
import {
  fetchHarnesses, fetchThreads, forkThread, postThread, type NewThread, type ThreadListFilter,
} from "../api"
import { observeThreadSocket } from "../streams/threadSocket"
import { seedThreadSummary } from "./liveThread"
import { createResource, resourceFamily, type Resource } from "./resource"
import type { CheckpointId, Harness, ThreadSummary } from "./threadTypes"

/** One list per filter, keyed by the filter's JSON. */
const threadLists = resourceFamily<ThreadSummary[]>((key, signal) => fetchThreads(JSON.parse(key) as ThreadListFilter, signal))

/** Every harness and its models: feeds the model picker, `capabilities` gate optional controls. */
export const harnessesResource = createResource<Harness[]>((signal) => fetchHarnesses(signal))

function listKey({ cwd, archived }: ThreadListFilter): string {
  return JSON.stringify({ cwd, archived })
}

/** The user's threads matching `filter`. */
export function threadListResource(filter: ThreadListFilter = {}): Resource<ThreadSummary[]> {
  return threadLists(listKey(filter))
}

function invalidateThreadLists() {
  for (const list of threadLists.members()) list.invalidate()
}

/** Keep every thread list live; returns the stop. */
export function watchThreadLists(): () => void {
  return observeThreadSocket({ onThreadsChanged: invalidateThreadLists, onResync: invalidateThreadLists }, { hold: true })
}

/** Start a thread, registered to the current user. */
export async function createThread(thread: NewThread): Promise<ThreadSummary> {
  const summary = await postThread(thread)
  seedThreadSummary(summary)
  invalidateThreadLists()
  return summary
}

/** A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user. */
export async function forkListedThread(threadId: string, checkpointId: CheckpointId): Promise<ThreadSummary> {
  const summary = await forkThread(threadId, checkpointId)
  seedThreadSummary(summary)
  invalidateThreadLists()
  return summary
}
