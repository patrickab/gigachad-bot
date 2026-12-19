// The user's thread lists and the harness catalog, shared by every view through `lib/resource`.
// - Lists stay live: a `threads_changed` frame or a socket reopen (frames lost while down) re-reads every list shown
// - `createThread` and `forkThread` re-read the lists themselves, so a new thread shows before its frame arrives
import { useEffect, useState, useSyncExternalStore } from "react"
import {
  fetchHarnesses, fetchThreads, forkThread as postFork, postThread, type NewThread, type ThreadListFilter,
} from "@/lib/backend/api"
import { createResource, resourceFamily, type Resource } from "@/lib/resource"
import { observeThreadSocket } from "./threadSocket"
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

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** `resource`'s value while mounted, loaded on mount; `error` is the first load's failure. */
function useResource<T>(resource: Resource<T>): { value: T | undefined; error: string | null } {
  const value = useSyncExternalStore(resource.subscribe, resource.get, resource.get)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    resource.load(controller.signal).then(
      () => setError(null),
      (cause: unknown) => { if (!controller.signal.aborted) setError(messageOf(cause)) },
    )
    return () => controller.abort()
  }, [resource])
  return { value, error }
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
