// Tests how useRootDiff asks again for patches that failed to load; only the two client calls are faked.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { act, cleanup, renderHook } from "@testing-library/react"
import { useRootDiff } from "@/features/editor/diff/useRootDiff"

const api = vi.hoisted(() => ({
  fetchRootDiffFiles: vi.fn<typeof import("@/lib/client/api").fetchRootDiffFiles>(),
  fetchRootFileDiff: vi.fn<typeof import("@/lib/client/api").fetchRootFileDiff>(),
}))
vi.mock("@/lib/client/api", () => api)

const POLL_INTERVAL_MS = 2000
const STEP_MS = 100
const LOADED = { supported: true, status: "modified", patch: "@@ -1 +1 @@\n-old\n+new\n" } as const

/** React renders only when `act` ends, so time passes in steps shorter than a poll. */
async function passTime(milliseconds: number) {
  for (let passed = 0; passed < milliseconds; passed += STEP_MS) await act(() => vi.advanceTimersByTimeAsync(STEP_MS))
}
const requestsFor = (path: string) => api.fetchRootFileDiff.mock.calls.filter(([, requested]) => requested === path).length

beforeEach(() => {
  vi.useFakeTimers()
  const file = { status: "modified", stamp: "1", added: 1, removed: 1 } as const
  api.fetchRootDiffFiles.mockReset().mockImplementation(async () => ({ is_git_repository: true, files: [{ ...file, path: "a.txt" }, { ...file, path: "b.txt" }] }))
  api.fetchRootFileDiff.mockReset()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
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
  const rendersOnceLoaded = renders
  await passTime(3 * POLL_INTERVAL_MS)
  expect(renders).toBe(rendersOnceLoaded)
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
