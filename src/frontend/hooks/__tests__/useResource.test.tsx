// Tests of `hooks/useResource` against a resource whose loads each test settles itself.
import { act, cleanup, renderHook } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"
import { useResource, useResourceOnMount } from "@/hooks/useResource"
import { revalidateOnActivation, type Resource } from "@/lib/client"

afterEach(cleanup)

/** A resource holding `initial` whose loads the test settles one by one, each with the signal it was given. */
function deferredResource<T>(initial: T | undefined) {
  let value = initial
  const listeners = new Set<() => void>()
  const loads: { signal: AbortSignal | undefined; resolve: (next: T) => void; reject: (cause: unknown) => void }[] = []
  const resource: Resource<T> = {
    get: () => value,
    subscribe: (listener) => {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    load: (signal) => new Promise<T>((resolve, reject) => {
      const settle = (next: T) => {
        value = next
        listeners.forEach((listener) => listener())
        resolve(next)
      }
      loads.push({ signal, resolve: settle, reject })
    }),
    invalidate: () => {},
    set: (next) => { value = next },
  }
  return { resource, loads }
}

describe("useResourceOnMount", () => {
  it("loads on mount even when the resource already holds a value", () => {
    const { resource, loads } = deferredResource("held")
    const { result } = renderHook(() => useResourceOnMount(resource))
    expect(result.current).toEqual({ value: "held", error: null, retry: expect.any(Function) })
    expect(loads).toHaveLength(1)
  })

  it("answers the failure's text and clears it after a successful load", async () => {
    const { resource, loads } = deferredResource<string>(undefined)
    const { result, rerender } = renderHook(({ source }) => useResourceOnMount(source), { initialProps: { source: resource } })
    await act(async () => { loads[0].reject(new Error("gone")) })
    expect(result.current).toEqual({ value: undefined, error: "gone", retry: expect.any(Function) })

    const retried = { ...resource }
    rerender({ source: retried })
    await act(async () => { loads[1].resolve("fresh") })
    expect(result.current).toEqual({ value: "fresh", error: null, retry: expect.any(Function) })
  })

  it("loads again on retry after a failure and clears the error", async () => {
    const { resource, loads } = deferredResource<string>(undefined)
    const { result } = renderHook(() => useResourceOnMount(resource))
    await act(async () => { loads[0].reject(new Error("gone")) })

    act(() => result.current.retry())
    expect(loads).toHaveLength(2)
    await act(async () => { loads[1].resolve("fresh") })
    expect(result.current.error).toBeNull()
  })

  it("aborts the load of a replaced resource and sets nothing from its late failure", async () => {
    const { resource, loads } = deferredResource<string>(undefined)
    const { result, rerender } = renderHook(({ source }) => useResourceOnMount(source), { initialProps: { source: resource } })
    rerender({ source: { ...resource } })
    expect(loads[0].signal?.aborted).toBe(true)
    await act(async () => { loads[0].reject(new Error("late")) })
    expect(result.current.error).toBeNull()
  })
})

describe("useResource", () => {
  it("does not load a resource that already holds a value", () => {
    const { resource, loads } = deferredResource("held")
    const { result } = renderHook(() => useResource(null, resource))
    expect(result.current).toBe("held")
    expect(loads).toHaveLength(0)
  })

  it("repeats a failed unlabelled first read when a tab comes to the front, until one succeeds", async () => {
    const { resource, loads } = deferredResource<string>(undefined)
    const { result } = renderHook(() => useResource(null, resource))
    await act(async () => {})
    await act(async () => { loads[0].reject(new Error("offline")) })
    expect(loads).toHaveLength(1)

    await act(async () => revalidateOnActivation())
    expect(loads).toHaveLength(2)
    await act(async () => { loads[1].resolve("fresh") })
    expect(result.current).toBe("fresh")

    await act(async () => revalidateOnActivation())
    expect(loads).toHaveLength(2)
  })

  it("does not repeat a failed unlabelled first read after unmount", async () => {
    const { resource, loads } = deferredResource<string>(undefined)
    const { unmount } = renderHook(() => useResource(null, resource))
    await act(async () => {})
    await act(async () => { loads[0].reject(new Error("offline")) })
    unmount()
    await act(async () => revalidateOnActivation())
    expect(loads).toHaveLength(1)
  })
})
