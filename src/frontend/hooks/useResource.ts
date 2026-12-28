// React bindings of the data layer's shared resources, loading them as startup reads or quietly.
"use client"

// Subscribe a component to shared resources. Two ways to load:
// - Load once (`useResource`, `useResourceState`, `useResourceFamily`, `useResourceFamilyState`): one read for every consumer while still unloaded
// - Load on mount (`useResourceOnMount`): every mount reads again, even over a held value, and answers the failure's text
// Consumes a `Resource` or `ResourceFamily` from `@/lib/client`. Provides a resource's value, through `useResourceState` its
// first read's failure, and through `useResourceFamily` the values of several members of a family.
// A first read with a label runs as a startup read, so a failure reaches the shared banner with its retry and 15 second bound.
// A null label reads quietly: a failure leaves the value unloaded until `revalidateStale` (a tab switch) or `enabled` turning on reads it again.

import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react"
import { useStartupRead } from "@/contexts/StartupReadContext"
import { syncCursorReady, retryWhenStale, type Resource, type ResourceFamily } from "@/lib/client"
import { describeError } from "@/lib/utils"

// The read stores its result in the resource, the subscription delivers it.
const ignore = () => {}
const noValue = () => undefined
const NO_VALUES: Readonly<Record<string, never>> = {}
const noValues = () => NO_VALUES

/** Run `load` once while `enabled`: as a startup read under `label`, or quietly for a null label. Keep `load` stable. */
function useFirstRead(label: string | null, load: (signal: AbortSignal) => Promise<unknown>, enabled: boolean): string | null {
  const { error } = useStartupRead(label ?? "", load, ignore, enabled && label !== null)
  const quiet = enabled && label === null
  const [quietFailure, setQuietFailure] = useState<{ load: typeof load; error: string } | null>(null)
  useEffect(() => {
    if (!quiet) return
    const controller = new AbortController()
    // Like a startup read, read once the change feed holds its head, so no later change is missed.
    const read = () => syncCursorReady().then(() => load(controller.signal)).catch((cause: unknown) => {
      if (controller.signal.aborted) return
      setQuietFailure({ load, error: describeError(cause) })
      retryWhenStale(read, controller.signal)
    })
    void read()
    return () => controller.abort()
  }, [quiet, load])
  if (label !== null) return error
  return quietFailure?.load === load ? quietFailure.error : null
}

/** `resource`'s value, undefined until loaded, and why its first read failed. Loads while `enabled` and still unloaded. */
export function useResourceState<T>(label: string | null, resource: Resource<T>, enabled = true): { value: T | undefined; error: string | null } {
  const value = useSyncExternalStore(resource.subscribe, resource.get, noValue)
  const error = useFirstRead(label, resource.load, enabled && value === undefined)
  return { value, error: value === undefined ? error : null }
}

/** `resource`'s value, undefined until loaded. Loads while `enabled` and still unloaded. */
export function useResource<T>(label: string | null, resource: Resource<T>, enabled = true): T | undefined {
  return useResourceState(label, resource, enabled).value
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

/** Values of `family`'s members under `keys`, the loaded ones only, the same object while none changed. Loads while `enabled` and one is unloaded. */
export function useResourceFamily<T>(label: string | null, family: ResourceFamily<T>, keys: readonly string[], enabled = true): Readonly<Record<string, T>> {
  return useResourceFamilyState(label, family, keys, enabled).values
}

/** As `useResourceFamily`, with the reason by key why a member that has no value yet could not be read. */
export function useResourceFamilyState<T>(
  label: string | null, family: ResourceFamily<T>, keys: readonly string[], enabled = true,
): { values: Readonly<Record<string, T>>; errors: Readonly<Record<string, string>> } {
  const keysId = JSON.stringify(keys)
  const store = useMemo(() => familyStore(family, JSON.parse(keysId) as string[]), [family, keysId])
  const values = useSyncExternalStore(store.subscribe, store.get, noValues)
  const errors = useSyncExternalStore(store.subscribeErrors, store.getErrors, noValues)
  useFirstRead(label, store.load, enabled && keys.some((key) => !(key in values)))
  return { values, errors }
}
