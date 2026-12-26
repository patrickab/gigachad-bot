import { afterEach, describe, expect, it, vi } from "vitest"
import { act, renderHook } from "@testing-library/react"

const api = vi.hoisted(() => ({ fetchRootDiffFiles: vi.fn(async () => ({ files: [{ path: "a.txt", status: "modified" }] })) }))
vi.mock("@/lib/client/api", () => api)
const watch = vi.hoisted(() => ({ listeners: new Map<string, (path: string) => void>() }))
vi.mock("@/lib/client/streams/fileWatch", () => ({
  watchCheckouts: (paths: string[], onChange: (path: string) => void) => {
    for (const path of paths) watch.listeners.set(path, onChange)
    return () => paths.forEach((path) => watch.listeners.delete(path))
  },
}))

import { useGitStatus } from "@/features/navigation/useGitStatus"

afterEach(() => {
  vi.useRealTimers()
  api.fetchRootDiffFiles.mockClear()
})

describe("useGitStatus", () => {
  it("reads when the sidebar opens, when a checkout changes and on focus, never on a timer", async () => {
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

    api.fetchRootDiffFiles.mockResolvedValueOnce({ files: [{ path: "src/b.txt", status: "untracked" }] })
    await act(async () => { watch.listeners.get("/repo")!("/repo") })
    expect(["/repo/a.txt", "/repo/src/b.txt", "/repo/src"].map(hook.result.current)).toEqual([undefined, "untracked", "dirty"])

    hook.rerender({ active: false })
    expect(watch.listeners.size).toBe(0)
  })

  it("keeps the newest state when an earlier read answers last", async () => {
    const slow = Promise.withResolvers<{ files: { path: string; status: string }[] }>()
    api.fetchRootDiffFiles.mockReturnValueOnce(slow.promise).mockResolvedValueOnce({ files: [] })
    const hook = renderHook(() => useGitStatus(["/repo"], true))
    await act(async () => { watch.listeners.get("/repo")!("/repo") })
    await act(async () => { slow.resolve({ files: [{ path: "a.txt", status: "modified" }] }) })
    expect(hook.result.current("/repo/a.txt")).toBeUndefined()
  })

  it("reads only the checkout that changed and keeps the marks of the others", async () => {
    const hook = renderHook(() => useGitStatus(["/repo", "/other"], true))
    await act(async () => {})
    api.fetchRootDiffFiles.mockClear()
    api.fetchRootDiffFiles.mockResolvedValueOnce({ files: [] })
    await act(async () => { watch.listeners.get("/other")!("/other") })
    expect(api.fetchRootDiffFiles.mock.calls).toEqual([["/other", false]])
    expect(["/repo/a.txt", "/other/a.txt"].map(hook.result.current)).toEqual(["modified", undefined])
  })
})
