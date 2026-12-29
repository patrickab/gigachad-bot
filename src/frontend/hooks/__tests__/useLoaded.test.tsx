// Which read's answer a key shows, across key changes, reloads and failures.
import { act, renderHook } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { useLoaded } from "@/hooks/useLoaded"

/** A `load` whose reads the test settles by key. */
function deferredLoad() {
  const pending = new Map<string, PromiseWithResolvers<string>>()
  const load = (key: string) => {
    const read = Promise.withResolvers<string>()
    pending.set(key, read)
    return read.promise
  }
  return { load, pending }
}

describe("useLoaded", () => {
  it("shows the value of the current key and drops a late answer for an earlier one", async () => {
    const { load, pending } = deferredLoad()
    const { result, rerender } = renderHook(({ key }) => useLoaded(key, load), { initialProps: { key: "a" as string | null } })
    expect(result.current).toMatchObject({ value: undefined, error: null })

    rerender({ key: "b" })
    await act(async () => { pending.get("a")!.resolve("A") })
    expect(result.current.value).toBeUndefined()

    await act(async () => { pending.get("b")!.resolve("B") })
    expect(result.current).toMatchObject({ value: "B", error: null })

    rerender({ key: null })
    expect(result.current).toMatchObject({ value: undefined, error: null })
  })

  it("reads the same key again on reload and drops the late answer of the read before", async () => {
    const reads: PromiseWithResolvers<string>[] = []
    const load = () => {
      const read = Promise.withResolvers<string>()
      reads.push(read)
      return read.promise
    }
    const { result } = renderHook(() => useLoaded("a", load))
    await act(async () => { reads[0]!.resolve("first") })
    expect(result.current.value).toBe("first")

    act(() => result.current.reload())
    act(() => result.current.reload())
    expect(result.current.value).toBeUndefined()
    await act(async () => { reads[1]!.resolve("late") })
    expect(result.current.value).toBeUndefined()
    await act(async () => { reads[2]!.resolve("newest") })
    expect(result.current.value).toBe("newest")
  })

  it("keys a failure to its key", async () => {
    const { load, pending } = deferredLoad()
    const { result, rerender } = renderHook(({ key }) => useLoaded(key, load), { initialProps: { key: "a" } })
    const cause = new Error("gone")
    await act(async () => { pending.get("a")!.reject(cause) })
    expect(result.current).toMatchObject({ value: undefined, error: cause })

    rerender({ key: "b" })
    expect(result.current).toMatchObject({ value: undefined, error: null })
  })
})
