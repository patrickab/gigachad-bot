// How views load a shared resource: on mount or only when empty, with retries, aborts and late failures.
import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { useAnnouncedResource, useQuietResource, useResourceOnMount } from "@/hooks/useResource"
import { architectureResource, createResource, revalidateOnActivation, type Resource } from "@/lib/client"

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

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
    load: (signal) => {
      const { promise, resolve, reject } = Promise.withResolvers<T>()
      const settle = (next: T) => {
        value = next
        listeners.forEach((listener) => listener())
        resolve(next)
      }
      loads.push({ signal, resolve: settle, reject })
      return promise
    },
    invalidate: () => {},
    reread: () => {},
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

describe("useAnnouncedResource", () => {
  it("shares one read between views that hear the same change, and keeps the value while a read fails", async () => {
    const read = vi.fn<() => Promise<string>>().mockResolvedValueOnce("first").mockRejectedValueOnce(new Error("backend down")).mockResolvedValueOnce("second")
    const resource = createResource(read)
    const views = [renderHook(() => useAnnouncedResource(resource)), renderHook(() => useAnnouncedResource(resource))]
    const announce = () => act(async () => { await Promise.all(views.map(({ result }) => result.current.readAgain())) })
    const shown = () => views.map(({ result }) => ({ value: result.current.value, error: result.current.error }))
    expect(read).not.toHaveBeenCalled()

    await announce()
    expect(shown()).toEqual(Array(2).fill({ value: "first", error: null }))
    await announce()
    expect(shown()).toEqual(Array(2).fill({ value: "first", error: "backend down" }))
    await announce()
    expect(shown()).toEqual(Array(2).fill({ value: "second", error: null }))
    expect(read).toHaveBeenCalledTimes(3)
  })
})

describe("useQuietResource", () => {
  it("does not load a resource that already holds a value", () => {
    const { resource, loads } = deferredResource("held")
    const { result } = renderHook(() => useQuietResource(resource))
    expect(result.current).toBe("held")
    expect(loads).toHaveLength(0)
  })

  it("repeats a failed quiet read when a tab comes to the front, until one succeeds", async () => {
    const { resource, loads } = deferredResource<string>(undefined)
    const { result } = renderHook(() => useQuietResource(resource))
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

  it("does not repeat a failed quiet read after unmount", async () => {
    const { resource, loads } = deferredResource<string>(undefined)
    const { unmount } = renderHook(() => useQuietResource(resource))
    await act(async () => {})
    await act(async () => { loads[0].reject(new Error("offline")) })
    unmount()
    await act(async () => revalidateOnActivation())
    expect(loads).toHaveLength(1)
  })
})

describe("the architecture when a tab comes to the front", () => {
  /** Answers every request with the architecture last put on disk. */
  function stubArchitectureOnDisk(initialTitle: string) {
    let title = initialTitle
    const fetchArchitecture = vi.fn(async () => Response.json({ model: { title } }))
    vi.stubGlobal("fetch", fetchArchitecture)
    return { fetchArchitecture, changeOnDisk: (next: string) => { title = next } }
  }

  const showArchitecture = () => renderHook(() => useQuietResource(architectureResource("proj")))

  it("shows the answer changed on disk", async () => {
    const { changeOnDisk } = stubArchitectureOnDisk("old")
    const { result } = showArchitecture()
    await waitFor(() => expect(result.current).toEqual({ model: { title: "old" } }))

    changeOnDisk("new")
    act(() => revalidateOnActivation())
    await waitFor(() => expect(result.current).toEqual({ model: { title: "new" } }))
  })

  it("is read anew by the next reader once no longer shown", async () => {
    const { fetchArchitecture, changeOnDisk } = stubArchitectureOnDisk("old")
    const closed = showArchitecture()
    await waitFor(() => expect(closed.result.current).toBeDefined())
    closed.unmount()

    changeOnDisk("new")
    act(() => revalidateOnActivation())
    expect(fetchArchitecture).toHaveBeenCalledTimes(1)
    const { result } = showArchitecture()
    await waitFor(() => expect(result.current).toEqual({ model: { title: "new" } }))
  })

  it("keeps the held value and notifies nobody when the answer is equal", async () => {
    const { fetchArchitecture } = stubArchitectureOnDisk("old")
    const { result } = showArchitecture()
    await waitFor(() => expect(result.current).toBeDefined())
    const held = result.current
    const listener = vi.fn()
    const unsubscribe = architectureResource("proj").subscribe(listener)

    revalidateOnActivation()
    await act(() => architectureResource("proj").load())
    unsubscribe()
    expect(fetchArchitecture).toHaveBeenCalledTimes(2)
    expect(listener).not.toHaveBeenCalled()
    expect(result.current).toBe(held)
  })
})
