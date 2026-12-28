// The harnesses a thread can run on, with their models and capabilities.
import { harnessesResource, type Harness } from "@/lib/client"
import { useResourceOnMount } from "@/hooks/useResource"

const NO_HARNESSES: Harness[] = []

/** Every harness, empty until read. */
export function useHarnesses(): Harness[] {
  return useResourceOnMount(harnessesResource).value ?? NO_HARNESSES
}

/** Every harness with the state of the read; `isSettled` once it answered or failed. */
export function useHarnessCatalog(): { harnesses: Harness[]; error: string | null; isSettled: boolean } {
  const { value, error } = useResourceOnMount(harnessesResource)
  return { harnesses: value ?? NO_HARNESSES, error, isSettled: value !== undefined || error !== null }
}
