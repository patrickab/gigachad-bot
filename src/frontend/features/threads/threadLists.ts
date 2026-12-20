// The user's thread lists and the harness catalog, shared by every view through `lib/resource`.
// - Lists stay live: a `threads_changed` frame or a socket reopen (frames lost while down) re-reads every list shown
// - `createThread` and `forkThread` re-read the lists themselves, so a new thread shows before its frame arrives
import { useEffect } from "react"
import {
  fetchHarnesses, fetchThreads, forkThread as postFork, postThread, type NewThread, type ThreadListFilter,
} from "@/lib/backend/api"
import { createResource, resourceFamily } from "@/lib/resource"
import { observeThreadSocket } from "./threadSocket"
import { useResource } from "./useResource"
import type { CheckpointId, Harness, ThreadSummary } from "./types"

const NO_THREADS: ThreadSummary[] = []
const NO_HARNESSES: Harness[] = []

/** One list per filter, keyed by the filter's JSON. */
const threadLists = resourceFamily<ThreadSummary[]>((key, signal) => fetchThreads(JSON.parse(key) as ThreadListFilter, signal))
const harnesses = createResource<Harness[]>(fetchHarnesses)

function listKey({ cwd, archived }: ThreadListFilter): string {
  return JSON.stringify({ cwd, archived })
}

function invalidateThreadLists() {
  for (const list of threadLists.members()) list.invalidate()
}

/** The user's threads matching `filter`, kept live. */
export function useThreads(filter: ThreadListFilter = {}): { threads: ThreadSummary[]; loading: boolean; error: string | null } {
  const { value, error } = useResource(threadLists(listKey(filter)))
  useEffect(() => observeThreadSocket({ onThreadsChanged: invalidateThreadLists, onOpen: invalidateThreadLists }, { hold: true }), [])
  return { threads: value ?? NO_THREADS, loading: value === undefined && error === null, error }
}

/** Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls. */
export function useHarnesses(): Harness[] {
  return useResource(harnesses).value ?? NO_HARNESSES
}

/** The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`). */
export function useHarnessCatalog(): { harnesses: Harness[]; error: string | null; isSettled: boolean } {
  const { value, error } = useResource(harnesses)
  return { harnesses: value ?? NO_HARNESSES, error, isSettled: value !== undefined || error !== null }
}

/** Start a thread, registered to the current user. */
export async function createThread(thread: NewThread): Promise<ThreadSummary> {
  const summary = await postThread(thread)
  invalidateThreadLists()
  return summary
}

/** A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user. */
export async function forkThread(threadId: string, checkpointId: CheckpointId): Promise<ThreadSummary> {
  const summary = await postFork(threadId, checkpointId)
  invalidateThreadLists()
  return summary
}
