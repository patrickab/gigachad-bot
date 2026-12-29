// A stand-in for `hooks/useResource` in tests that read no backend data: every read stays unanswered.
// Spread its result into the file's `vi.mock` of the hooks; `useResourceOnMount` stays real.
type ResourceHooks = typeof import("@/hooks/useResource")

// One object per answer: a new one on every render would rerun the effects that depend on it
const UNREAD_STATE = { value: undefined, error: null }
const NO_VALUES = {}
const NO_FAMILY_STATE = { values: {}, errors: {} }

/** `hooks/useResource` whose reads never answer; `useResourceOnMount` stays real. */
export function unreadResources(actual: ResourceHooks): Partial<ResourceHooks> {
  return {
    ...actual,
    useResource: () => undefined,
    useResourceState: () => UNREAD_STATE,
    useQuietResource: () => undefined,
    useQuietResourceState: () => UNREAD_STATE,
    useResourceFamily: () => NO_VALUES,
    useQuietResourceFamily: () => NO_VALUES,
    useQuietResourceFamilyState: () => NO_FAMILY_STATE,
  }
}
