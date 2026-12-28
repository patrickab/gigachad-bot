import { act, cleanup, renderHook } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"
import { useLoaded } from "@/hooks/useLoaded"

afterEach(cleanup)

/** A `load` whose reads the test settles by key. */
function deferredLoad() {
  const pending = new Map<string, { resolve: (value: string) => void; reject: (cause: unknown) => void }>()
  const load = (key: string) => new Promise<string>((resolve, reject) => { pending.set(key, { resolve, reject }) })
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
    const answers: ((value: string) => void)[] = []
    const load = () => new Promise<string>((resolve) => { answers.push(resolve) })
    const { result } = renderHook(() => useLoaded("a", load))
    await act(async () => { answers[0]!("first") })
    expect(result.current.value).toBe("first")

    act(() => result.current.reload())
    act(() => result.current.reload())
    expect(result.current.value).toBeUndefined()
    await act(async () => { answers[1]!("late") })
    expect(result.current.value).toBeUndefined()
    await act(async () => { answers[2]!("newest") })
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
