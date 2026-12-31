import { afterEach, describe, expect, it, vi } from "vitest"
import { act, renderHook } from "@testing-library/react"

const api = vi.hoisted(() => ({ fetchRootDiffFiles: vi.fn(async () => ({ files: [{ path: "a.txt", status: "modified" }] })) }))
vi.mock("@/lib/client/api", () => api)
const watch = vi.hoisted(() => ({ listeners: new Map<string, (path: string) => void>(), onUnwatched: null as ((path: string) => void) | null }))
vi.mock("@/lib/client/streams/fileWatch", () => ({
  watchCheckouts: (paths: string[], onChange: (path: string) => void, { onUnwatched }: { onUnwatched: (path: string) => void }) => {
    for (const path of paths) watch.listeners.set(path, onChange)
    watch.onUnwatched = onUnwatched
    return () => paths.forEach((path) => watch.listeners.delete(path))
  },
}))

import { useGitStatus } from "@/features/navigation/useGitStatus"

const focusWindow = () => act(async () => { window.dispatchEvent(new Event("focus")) })
const readRoots = () => (api.fetchRootDiffFiles.mock.calls as unknown[][]).map(([root]) => root)

async function showPage(isVisible: boolean) {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(isVisible ? "visible" : "hidden")
  await act(async () => { document.dispatchEvent(new Event("visibilitychange")) })
}

afterEach(() => {
  vi.restoreAllMocks()
  vi.useRealTimers()
  api.fetchRootDiffFiles.mockClear()
})

describe("useGitStatus", () => {
  it("reads when the sidebar opens and when a checkout changes, never on a timer or on focus", async () => {
    vi.useFakeTimers()
    const hook = renderHook(() => useGitStatus(["/repo"]))
    await act(async () => {})
    expect(api.fetchRootDiffFiles).toHaveBeenCalledTimes(1)
    expect(hook.result.current("/repo/a.txt")).toBe("modified")

    await act(async () => { await vi.advanceTimersByTimeAsync(60_000) })
    expect(api.fetchRootDiffFiles).toHaveBeenCalledTimes(1)

    await focusWindow()
    expect(api.fetchRootDiffFiles).toHaveBeenCalledTimes(1)

    api.fetchRootDiffFiles.mockResolvedValueOnce({ files: [{ path: "src/b.txt", status: "untracked" }] })
    await act(async () => { watch.listeners.get("/repo")!("/repo") })
    expect(["/repo/a.txt", "/repo/src/b.txt", "/repo/src"].map(hook.result.current)).toEqual([undefined, "untracked", "dirty"])

    hook.unmount()
    expect(watch.listeners.size).toBe(0)
  })

  it("reads on focus the roots the server does not watch", async () => {
    renderHook(() => useGitStatus(["/repo", "/huge"]))
    await act(async () => { watch.onUnwatched!("/huge") })
    api.fetchRootDiffFiles.mockClear()
    await focusWindow()
    expect(readRoots()).toEqual(["/huge"])
  })

  it("reads on focus a root whose last read failed, until a read succeeds", async () => {
    api.fetchRootDiffFiles.mockRejectedValueOnce(new Error("git is busy"))
    const hook = renderHook(() => useGitStatus(["/repo", "/other"]))
    await act(async () => {})
    api.fetchRootDiffFiles.mockClear()
    await focusWindow()
    expect(readRoots()).toEqual(["/repo"])
    expect(hook.result.current("/repo/a.txt")).toBe("modified")
    await focusWindow()
    expect(readRoots()).toEqual(["/repo"])
  })

  it("reads every root when the page comes into sight", async () => {
    renderHook(() => useGitStatus(["/repo", "/other"]))
    await showPage(false)
    api.fetchRootDiffFiles.mockClear()
    await showPage(true)
    expect(readRoots()).toEqual(["/repo", "/other"])
  })

  it("keeps the newest state when an earlier read answers last", async () => {
    const slow = Promise.withResolvers<{ files: { path: string; status: string }[] }>()
    api.fetchRootDiffFiles.mockReturnValueOnce(slow.promise).mockResolvedValueOnce({ files: [] })
    const hook = renderHook(() => useGitStatus(["/repo"]))
    await act(async () => { watch.listeners.get("/repo")!("/repo") })
    await act(async () => { slow.resolve({ files: [{ path: "a.txt", status: "modified" }] }) })
    expect(hook.result.current("/repo/a.txt")).toBeUndefined()
  })

  it("reads only the checkout that changed and keeps the marks of the others", async () => {
    const hook = renderHook(() => useGitStatus(["/repo", "/other"]))
    await act(async () => {})
    api.fetchRootDiffFiles.mockClear()
    api.fetchRootDiffFiles.mockResolvedValueOnce({ files: [] })
    await act(async () => { watch.listeners.get("/other")!("/other") })
    expect(api.fetchRootDiffFiles.mock.calls).toEqual([["/other", false]])
    expect(["/repo/a.txt", "/other/a.txt"].map(hook.result.current)).toEqual(["modified", undefined])
  })
})
