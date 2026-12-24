// React bindings of the harness catalog (`@/lib/client`'s `state/threadLists.ts`); the session lists are bound in `threadSessions.ts`.
import { harnessesResource, type Harness } from "@/lib/client"
import { useResourceOnMount } from "@/hooks/useResource"

const NO_HARNESSES: Harness[] = []

/** Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls. */
export function useHarnesses(): Harness[] {
  return useResourceOnMount(harnessesResource).value ?? NO_HARNESSES
}

/** The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`). */
export function useHarnessCatalog(): { harnesses: Harness[]; error: string | null; isSettled: boolean } {
  const { value, error } = useResourceOnMount(harnessesResource)
  return { harnesses: value ?? NO_HARNESSES, error, isSettled: value !== undefined || error !== null }
}
