// Subscribes a component to a `@/lib/client` resource and loads it while mounted.
import { useEffect, useState, useSyncExternalStore } from "react"
import type { Resource } from "@/lib/client"

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** `resource`'s value while mounted, loaded on mount; `error` is the first load's failure. */
export function useResource<T>(resource: Resource<T>): { value: T | undefined; error: string | null } {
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
