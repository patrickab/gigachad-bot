import { afterEach, describe, expect, it, vi } from "vitest"
import { act, renderHook } from "@testing-library/react"

const api = vi.hoisted(() => ({ fetchRootDiffFiles: vi.fn(async () => ({ files: [{ path: "a.txt", status: "modified" }] })) }))
vi.mock("@/lib/backend/api", () => api)

import { useGitStatus } from "@/features/navigation/useGitStatus"

afterEach(() => {
  vi.useRealTimers()
  api.fetchRootDiffFiles.mockClear()
})

describe("useGitStatus", () => {
  it("reads when the sidebar opens and on focus, never on a timer", async () => {
    vi.useFakeTimers()
    const hook = renderHook(({ active }) => useGitStatus(["/repo"], active), { initialProps: { active: false } })
    await act(async () => { await vi.advanceTimersByTimeAsync(60_000) })
    expect(api.fetchRootDiffFiles).not.toHaveBeenCalled()

    hook.rerender({ active: true })
    await act(async () => {})
    expect(api.fetchRootDiffFiles).toHaveBeenCalledTimes(1)
    expect(hook.result.current("/repo/a.txt")).toBe("modified")

    await act(async () => { await vi.advanceTimersByTimeAsync(60_000) })
    expect(api.fetchRootDiffFiles).toHaveBeenCalledTimes(1)

    await act(async () => { window.dispatchEvent(new Event("focus")) })
    expect(api.fetchRootDiffFiles).toHaveBeenCalledTimes(2)
  })
})
