// Subscribes components to the data layer's shared resources.
// - Startup reads carry a label: a failure reaches the shared banner with its retry and time limit
// - Quiet reads leave a failed value unloaded until a tab switch or `enabled` turning on reads it again
"use client"

import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react"
import { useStartupRead } from "@/contexts/StartupReadContext"
import { syncCursorReady, retryWhenStale, type Resource, type ResourceFamily } from "@/lib/client"
import { describeError } from "@/lib/utils"

// A loaded value arrives through the subscription.
const ignore = () => {}
const noValue = () => undefined
const NO_VALUES: Readonly<Record<string, never>> = {}
const noValues = () => NO_VALUES

/** Run the stable `load` while `enabled`, again after a failure once it is revalidated. */
function useQuietRead(load: (signal: AbortSignal) => Promise<unknown>, enabled: boolean): void {
  useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    // Read once the change feed holds its head, so no later change is missed.
    const read = () => syncCursorReady().then(() => load(controller.signal)).catch(() => retryWhenStale(read, controller.signal))
    void read()
    return () => controller.abort()
  }, [enabled, load])
}

function useHeldValue<T>(resource: Resource<T>): T | undefined {
  return useSyncExternalStore(resource.subscribe, resource.get, noValue)
}

/** `resource`'s value, undefined until loaded, and why its startup read failed. Loads while `enabled` and still unloaded. */
export function useResourceState<T>(label: string, resource: Resource<T>, enabled = true): { value: T | undefined; error: string | null } {
  const value = useHeldValue(resource)
  const { error } = useStartupRead(label, resource.load, ignore, enabled && value === undefined)
  return { value, error: value === undefined ? error : null }
}

/** `resource`'s value, undefined until loaded, by a startup read. Loads while `enabled` and still unloaded. */
export function useResource<T>(label: string, resource: Resource<T>, enabled = true): T | undefined {
  return useResourceState(label, resource, enabled).value
}

/** `resource`'s value, undefined until loaded, by a quiet read. Loads while `enabled` and still unloaded. */
export function useQuietResource<T>(resource: Resource<T>, enabled = true): T | undefined {
  const value = useHeldValue(resource)
  useQuietRead(resource.load, enabled && value === undefined)
  return value
}

/** `resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds, `retry` loads again. */
export function useResourceOnMount<T>(resource: Resource<T>): { value: T | undefined; error: string | null; retry: () => void } {
  const value = useSyncExternalStore(resource.subscribe, resource.get, resource.get)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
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
  }, [resource, attempt])
  const retry = useCallback(() => setAttempt((current) => current + 1), [])
  return { value, error, retry }
}

/** The members of `family` under `keys` as one store whose snapshot changes only when a member's value does. */
function familyStore<T>(family: ResourceFamily<T>, keys: string[]) {
  const members = keys.map((key) => [key, family(key)] as const)
  let seen: (T | undefined)[] = members.map(() => undefined)
  let snapshot: Readonly<Record<string, T>> = NO_VALUES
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
    load: (signal: AbortSignal) => Promise.all(members.filter(([, member]) => member.get() === undefined).map(([, member]) => member.load(signal))),
  }
}

function useFamilyValues<T>(family: ResourceFamily<T>, keys: readonly string[]) {
  const keysId = JSON.stringify(keys)
  const store = useMemo(() => familyStore(family, JSON.parse(keysId) as string[]), [family, keysId])
  const values = useSyncExternalStore(store.subscribe, store.get, noValues)
  return { values, load: store.load, isIncomplete: keys.some((key) => !(key in values)) }
}

/** Loaded values of `family`'s members under `keys`, the same object while none changed. Loads by a startup read while `enabled` and one is unloaded. */
export function useResourceFamily<T>(label: string, family: ResourceFamily<T>, keys: readonly string[], enabled = true): Readonly<Record<string, T>> {
  const { values, load, isIncomplete } = useFamilyValues(family, keys)
  useStartupRead(label, load, ignore, enabled && isIncomplete)
  return values
}

/** Like `useResourceFamily`, loading by a quiet read. */
export function useQuietResourceFamily<T>(family: ResourceFamily<T>, keys: readonly string[], enabled = true): Readonly<Record<string, T>> {
  const { values, load, isIncomplete } = useFamilyValues(family, keys)
  useQuietRead(load, enabled && isIncomplete)
  return values
}
