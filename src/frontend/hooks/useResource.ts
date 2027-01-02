// Subscribes components to the data layer's shared resources.
// - Startup reads carry a label: a failure reaches the shared banner with its retry and time limit
// - Quiet reads leave a failed value unloaded until stale data is revalidated (a tab switch, a return to the foreground,
//   a reconnect of the thread socket) or `enabled` turns on again
"use client"

import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react"
import { useAreReadsDue } from "@/contexts/FirstPaintContext"
import { useStartupRead } from "@/contexts/StartupReadContext"
import { syncCursorReady, retryWhenStale, type Resource, type ResourceFamily } from "@/lib/client"
import { describeError } from "@/lib/utils"

// A loaded value arrives through the subscription.
const ignore = () => {}
const noValue = () => undefined
const NO_VALUES: Readonly<Record<string, never>> = {}
const noValues = () => NO_VALUES

/** Run the stable `load` while `enabled`, again after a failure once it is revalidated. Answers why it failed. */
function useQuietRead(load: (signal: AbortSignal) => Promise<unknown>, enabled: boolean): string | null {
  const [failure, setFailure] = useState<{ load: typeof load; error: string } | null>(null)
  useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    const read = async () => {
      try {
        await load(controller.signal)
      } catch (cause) {
        if (controller.signal.aborted) return
        setFailure({ load, error: describeError(cause) })
        retryWhenStale(() => void read(), controller.signal)
      }
    }
    // Read once the change feed holds its head, so no later change is missed. A retry loads at once: it joins the resource's own.
    void syncCursorReady().then(read)
    return () => controller.abort()
  }, [enabled, load])
  return failure?.load === load ? failure.error : null
}

function useHeldValue<T>(resource: Resource<T>): T | undefined {
  return useSyncExternalStore(resource.subscribe, resource.get, noValue)
}

/** `resource`'s value, undefined until loaded, and why its startup read failed. Loads while `enabled` and still unloaded. */
export function useResourceState<T>(label: string, resource: Resource<T>, enabled = true): { value: T | undefined; error: string | null } {
  const value = useHeldValue(resource)
  const error = useStartupRead(label, resource.load, ignore, enabled && value === undefined)
  return { value, error: value === undefined ? error : null }
}

/** `resource`'s value, undefined until loaded, by a startup read. Loads while `enabled` and still unloaded. */
export function useResource<T>(label: string, resource: Resource<T>, enabled = true): T | undefined {
  return useResourceState(label, resource, enabled).value
}

/** `resource`'s value, undefined until loaded, by a quiet read, and why that read failed. Loads while `enabled` and still unloaded. */
export function useQuietResourceState<T>(resource: Resource<T>, enabled = true): { value: T | undefined; error: string | null } {
  const value = useHeldValue(resource)
  const error = useQuietRead(resource.load, enabled && value === undefined)
  return { value, error: value === undefined ? error : null }
}

/** The value of `useQuietResourceState`. */
export function useQuietResource<T>(resource: Resource<T>, enabled = true): T | undefined {
  return useQuietResourceState(resource, enabled).value
}

/** `resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds, `retry` loads again. */
export function useResourceOnMount<T>(resource: Resource<T>): { value: T | undefined; error: string | null; retry: () => void } {
  const value = useSyncExternalStore(resource.subscribe, resource.get, resource.get)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const areReadsDue = useAreReadsDue()
  useEffect(() => {
    if (!areReadsDue) return
    const controller = new AbortController()
    // A later read of another consumer delivers a value too
    const unsubscribe = resource.subscribe(() => setError(null))
    resource.load(controller.signal).then(
      () => { if (!controller.signal.aborted) setError(null) },
      (cause: unknown) => { if (!controller.signal.aborted) setError(describeError(cause)) },
    )
    return () => {
      unsubscribe()
      controller.abort()
    }
  }, [resource, attempt, areReadsDue])
  const retry = useCallback(() => setAttempt((current) => current + 1), [])
  return { value, error, retry }
}

/**
 * `resource`'s value for a view that hears of changes itself and then calls `readAgain`, which settles with the read and never
 * rejects. Loads nothing on its own. `error` says why the last read failed; the value read before stays.
 */
export function useAnnouncedResource<T>(resource: Resource<T>): { value: T | undefined; error: string | null; readAgain: () => Promise<void> } {
  const value = useSyncExternalStore(resource.subscribe, resource.get, resource.get)
  const [failure, setFailure] = useState<{ resource: Resource<T>; value: T | undefined; error: string } | null>(null)
  const readAgain = useCallback(async () => {
    resource.invalidate()
    try {
      await resource.load()
      setFailure(null)
    } catch (cause) {
      setFailure({ resource, value: resource.get(), error: describeError(cause) })
    }
  }, [resource])
  // A value that arrived since, e.g. by another view's read, outdates the failure
  const isFailureCurrent = failure?.resource === resource && failure.value === value
  return { value, error: isFailureCurrent ? failure.error : null, readAgain }
}

/** The members of `family` under `keys` as one store whose snapshot changes only when a member's value does. */
function familyStore<T>(family: ResourceFamily<T>, keys: string[]) {
  const members = keys.map((key) => [key, family(key)] as const)
  let seen: (T | undefined)[] = members.map(() => undefined)
  let snapshot: Readonly<Record<string, T>> = NO_VALUES
  let errors: Readonly<Record<string, string>> = NO_VALUES
  const errorListeners = new Set<() => void>()
  const loadMember = async (key: string, member: Resource<T>, signal: AbortSignal) => {
    try {
      await member.load(signal)
    } catch (cause) {
      if (!signal.aborted) {
        errors = { ...errors, [key]: describeError(cause) }
        errorListeners.forEach((listener) => listener())
      }
      throw cause
    }
  }
  return {
    subscribe: (listener: () => void) => {
      const stops = members.map(([, member]) => member.subscribe(listener))
      return () => stops.forEach((stop) => stop())
    },
    get: () => {
      const current = members.map(([, member]) => member.get())
      if (current.some((value, index) => value !== seen[index])) {
        seen = current
        snapshot = Object.fromEntries(members.flatMap(([key], index) => current[index] === undefined ? [] : [[key, current[index]]]))
      }
      return snapshot
    },
    subscribeErrors: (listener: () => void) => {
      errorListeners.add(listener)
      return () => { errorListeners.delete(listener) }
    },
    getErrors: () => errors,
    load: (signal: AbortSignal) => Promise.all(members.filter(([, member]) => member.get() === undefined).map(([key, member]) => loadMember(key, member, signal))),
  }
}

function useFamilyValues<T>(family: ResourceFamily<T>, keys: readonly string[]) {
  const keysId = JSON.stringify(keys)
  const store = useMemo(() => familyStore(family, JSON.parse(keysId) as string[]), [family, keysId])
  const values = useSyncExternalStore(store.subscribe, store.get, noValues)
  return { store, values, isIncomplete: keys.some((key) => !(key in values)) }
}

/** Loaded values of `family`'s members under `keys`, the same object while none changed. Loads by a startup read while one is unloaded. */
export function useResourceFamily<T>(label: string, family: ResourceFamily<T>, keys: readonly string[]): Readonly<Record<string, T>> {
  const { store, values, isIncomplete } = useFamilyValues(family, keys)
  useStartupRead(label, store.load, ignore, isIncomplete)
  return values
}

/** Like `useResourceFamily`, loading by a quiet read. `errors` says by key why a member without a value could not be read. */
export function useQuietResourceFamilyState<T>(
  family: ResourceFamily<T>, keys: readonly string[], enabled = true,
): { values: Readonly<Record<string, T>>; errors: Readonly<Record<string, string>> } {
  const { store, values, isIncomplete } = useFamilyValues(family, keys)
  const errors = useSyncExternalStore(store.subscribeErrors, store.getErrors, noValues)
  useQuietRead(store.load, enabled && isIncomplete)
  return { values, errors }
}

/** The values of `useQuietResourceFamilyState`. */
export function useQuietResourceFamily<T>(family: ResourceFamily<T>, keys: readonly string[], enabled = true): Readonly<Record<string, T>> {
  return useQuietResourceFamilyState(family, keys, enabled).values
}
