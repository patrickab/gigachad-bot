// React bindings of the user's thread lists and the harness catalog (`@/lib/client`'s `state/threadLists.ts`).
import { useEffect } from "react"
import { harnessesResource, threadListResource, watchThreadLists, type Harness, type ThreadListFilter, type ThreadSummary } from "@/lib/client"
import { useResourceOnMount } from "@/hooks/useResource"

const NO_THREADS: ThreadSummary[] = []
const NO_HARNESSES: Harness[] = []

/** The user's threads matching `filter`, kept live. */
export function useThreads(filter: ThreadListFilter = {}): { threads: ThreadSummary[]; loading: boolean; error: string | null } {
  const { value, error } = useResourceOnMount(threadListResource(filter))
  useEffect(watchThreadLists, [])
  return { threads: value ?? NO_THREADS, loading: value === undefined && error === null, error }
}

/** Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls. */
export function useHarnesses(): Harness[] {
  return useResourceOnMount(harnessesResource).value ?? NO_HARNESSES
}

/** The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`). */
export function useHarnessCatalog(): { harnesses: Harness[]; error: string | null; isSettled: boolean } {
  const { value, error } = useResourceOnMount(harnessesResource)
  return { harnesses: value ?? NO_HARNESSES, error, isSettled: value !== undefined || error !== null }
}
