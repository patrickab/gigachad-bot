// Tests when useRootDiff reads the file list and asks again for failed patches; the two client calls and the checkout watch are faked.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { act, cleanup, renderHook } from "@testing-library/react"
import { useRootDiff } from "@/features/editor/diff/useRootDiff"

const api = vi.hoisted(() => ({
  fetchRootDiffFiles: vi.fn<typeof import("@/lib/client/api").fetchRootDiffFiles>(),
  fetchRootFileDiff: vi.fn<typeof import("@/lib/client/api").fetchRootFileDiff>(),
}))
vi.mock("@/lib/client/api", () => api)
type WatchCheckouts = typeof import("@/lib/client/streams/fileWatch").watchCheckouts
/** What the view under test registered, null while it follows nothing: a test reports by calling it. */
const watch = vi.hoisted(() => ({ registered: null as { onChange: () => void; onSaved: () => void; onUnwatched: () => void } | null }))
vi.mock("@/lib/client/streams/fileWatch", () => ({
  watchCheckouts: ((checkouts, onChange, listeners) => {
    const [root] = checkouts
    watch.registered = { onChange: () => onChange(root), onSaved: () => listeners?.onSaved?.(root), onUnwatched: () => listeners?.onUnwatched?.(root) }
    return () => { watch.registered = null }
  }) satisfies WatchCheckouts,
}))

const POLL_INTERVAL_MS = 2000
const STEP_MS = 100
const MINUTE_MS = 60_000
const LOADED = { supported: true, status: "modified", patch: "@@ -1 +1 @@\n-old\n+new\n" } as const

/** React renders only when `act` ends, so time passes in steps shorter than a poll. */
async function passTime(milliseconds: number) {
  for (let passed = 0; passed < milliseconds; passed += STEP_MS) await act(() => vi.advanceTimersByTimeAsync(STEP_MS))
}
const listReads = () => api.fetchRootDiffFiles.mock.calls.length
function setPageVisibility(state: DocumentVisibilityState) {
  Object.defineProperty(document, "visibilityState", { configurable: true, value: state })
  act(() => { document.dispatchEvent(new Event("visibilitychange")) })
}
const requestsFor = (path: string) => api.fetchRootFileDiff.mock.calls.filter(([, requested]) => requested === path).length

beforeEach(() => {
  vi.useFakeTimers()
  const file = { status: "modified", stamp: "1", added: 1, removed: 1 } as const
  api.fetchRootDiffFiles.mockReset().mockImplementation(async () => ({ is_git_repository: true, files: [{ ...file, path: "a.txt" }, { ...file, path: "b.txt" }] }))
  api.fetchRootFileDiff.mockReset().mockResolvedValue(LOADED)
})

afterEach(() => {
  cleanup()
  Reflect.deleteProperty(document, "visibilityState")
  vi.useRealTimers()
})

it("reads the list once per report, focus or revision, and not at all in between", async () => {
  const { rerender } = renderHook(({ revision }) => useRootDiff("root", revision), { initialProps: { revision: 0 } })
  await passTime(3 * MINUTE_MS)
  expect(listReads()).toBe(1)

  const triggers = [
    () => watch.registered!.onChange(),
    () => watch.registered!.onSaved(),
    () => window.dispatchEvent(new Event("focus")),
    () => rerender({ revision: 1 }),
  ]
  for (const [index, trigger] of triggers.entries()) {
    act(trigger)
    await passTime(3 * POLL_INTERVAL_MS)
    expect(listReads()).toBe(index + 2)
  }
})

it("follows and reads nothing while the page is hidden, and reads once when it shows again", async () => {
  renderHook(() => useRootDiff("root", 0))
  await passTime(POLL_INTERVAL_MS)

  setPageVisibility("hidden")
  act(() => { window.dispatchEvent(new Event("focus")) })
  await passTime(MINUTE_MS)
  expect(watch.registered).toBeNull()
  expect(listReads()).toBe(1)

  setPageVisibility("visible")
  await passTime(MINUTE_MS)
  expect(listReads()).toBe(2)
})

it("reads once more after a slow read during which reports came, so the newest list stays", async () => {
  const listing = (path: string) => ({ is_git_repository: true, files: [{ path, status: "modified" as const, stamp: "1", added: 1, removed: 1 }] })
  let endSlowRead = () => {}
  api.fetchRootDiffFiles
    .mockImplementationOnce(() => new Promise((resolve) => { endSlowRead = () => resolve(listing("old.txt")) }))
    .mockResolvedValue(listing("new.txt"))
  const { result, rerender } = renderHook(({ revision }) => useRootDiff("root", revision), { initialProps: { revision: 0 } })
  act(() => { watch.registered!.onChange(); watch.registered!.onSaved() })
  rerender({ revision: 1 })
  await passTime(POLL_INTERVAL_MS)
  expect(listReads()).toBe(1)

  endSlowRead()
  await passTime(POLL_INTERVAL_MS)
  expect(listReads()).toBe(2)
  expect(result.current.changes?.files[0].path).toBe("new.txt")
})

it("polls an unwatched checkout until a report shows that it is watched", async () => {
  renderHook(() => useRootDiff("root", 0))
  await passTime(POLL_INTERVAL_MS)
  act(() => watch.registered!.onUnwatched())
  const readsBefore = listReads()
  await passTime(5 * POLL_INTERVAL_MS)
  expect(listReads() - readsBefore).toBeGreaterThanOrEqual(5)

  act(() => watch.registered!.onChange())
  await passTime(POLL_INTERVAL_MS)
  const readsOnceWatched = listReads()
  await passTime(MINUTE_MS)
  expect(listReads()).toBe(readsOnceWatched)
})

it("asks again for a list that failed to load, until it loads", async () => {
  api.fetchRootDiffFiles.mockRejectedValueOnce(new Error("git timeout"))
  const { result } = renderHook(() => useRootDiff("root", 0))
  await passTime(2 * POLL_INTERVAL_MS)
  expect(result.current.changes?.files).toHaveLength(2)
  const readsOnceLoaded = listReads()
  await passTime(MINUTE_MS)
  expect(listReads()).toBe(readsOnceLoaded)
})

it("asks again for a failed patch only, until it loads, then stops rendering", async () => {
  let failuresLeft = 2
  api.fetchRootFileDiff.mockImplementation(async (_root, path) => {
    if (path === "a.txt" && failuresLeft-- > 0) throw new Error("backend restart")
    return LOADED
  })
  let renders = 0
  const { result } = renderHook(() => { renders++; return useRootDiff("root", 0) })

  await passTime(5 * POLL_INTERVAL_MS)

  expect(result.current.patches["a.txt"]).toMatchObject({ failed: false, lines: expect.any(Array) })
  expect(requestsFor("a.txt")).toBe(3)
  expect(requestsFor("b.txt")).toBe(1)
  const [rendersOnceLoaded, readsOnceLoaded] = [renders, listReads()]
  await passTime(MINUTE_MS)
  expect(renders).toBe(rendersOnceLoaded)
  expect(listReads()).toBe(readsOnceLoaded)
})

it("asks for a patch that keeps failing once per poll at most, and not while hidden", async () => {
  api.fetchRootFileDiff.mockImplementation(async (_root, path) => {
    if (path === "a.txt") throw new Error("git timeout")
    return LOADED
  })
  renderHook(() => useRootDiff("root", 0))
  await passTime(10 * POLL_INTERVAL_MS)
  expect(requestsFor("a.txt")).toBeGreaterThan(5)
  expect(requestsFor("a.txt")).toBeLessThanOrEqual(11)
  expect(requestsFor("b.txt")).toBe(1)

  setPageVisibility("hidden")
  const requestsOnceHidden = requestsFor("a.txt")
  await passTime(MINUTE_MS)
  expect(requestsFor("a.txt")).toBe(requestsOnceHidden)
})

it("neither cancels nor doubles a retry that takes longer than several polls", async () => {
  const slowRetry = () => new Promise<typeof LOADED>((resolve) => setTimeout(() => resolve(LOADED), 4 * POLL_INTERVAL_MS))
  let isFirstRequest = true
  api.fetchRootFileDiff.mockImplementation(async (_root, path) => {
    if (path !== "a.txt") return LOADED
    if (!isFirstRequest) return slowRetry()
    isFirstRequest = false
    throw new Error("git timeout")
  })
  const { result } = renderHook(() => useRootDiff("root", 0))

  await passTime(8 * POLL_INTERVAL_MS)

  expect(result.current.patches["a.txt"]).toMatchObject({ failed: false })
  expect(requestsFor("a.txt")).toBe(2)
})
