// What useBranchDiff reads, keeps and drops as its revision, its read and its answers change; the read is faked.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { createElement, type ReactNode } from "react"
import { act, renderHook, waitFor } from "@testing-library/react"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import type { BranchChanges } from "@/lib/domain/files"
import { parseBranchDiff } from "../branchPatch"
import { useBranchDiff, useLiveBranchDiff } from "../useBranchDiff"

const watch = vi.hoisted(() => ({ onChange: () => {}, onUnwatched: () => {} }))
vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<object>(),
  watchCheckouts: (_paths: string[], onChange: () => void, { onUnwatched }: { onUnwatched: () => void }) => {
    Object.assign(watch, { onChange, onUnwatched })
    return () => {}
  },
}))

const MODIFIED = `diff --git a/src/a.ts b/src/a.ts
index 1111111..2222222 100644
--- a/src/a.ts
+++ b/src/a.ts
@@ -1,3 +1,3 @@
 const one = 1
-const two = 3
+const two = 2
 const three = 3
`
const ADDED = `diff --git a/docs/new file.md b/docs/new file.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/docs/new file.md
@@ -0,0 +1,2 @@
+# New
+text
`
const DELETED = `diff --git a/old.py b/old.py
deleted file mode 100644
index 4444444..0000000
--- a/old.py
+++ /dev/null
@@ -1 +0,0 @@
-print("old")
`
const BINARY = `diff --git a/img/logo.png b/img/logo.png
new file mode 100644
index 0000000..5555555
Binary files /dev/null and b/img/logo.png differ
`
const read = vi.fn<() => Promise<BranchChanges>>()

beforeEach(() => {
  read.mockReset()
})

type ChangedFile = BranchChanges["files"][number]
const counts = (path: string, added: number, removed: number): ChangedFile => ({ path, added, removed })
const A = counts("src/a.ts", 1, 1)
const NEW = counts("docs/new file.md", 2, 0)
const OLD = counts("old.py", 0, 1)
const LOGO = counts("img/logo.png", 0, 0)

describe("parseBranchDiff", () => {
  it("shows the core's files in its order with its counts, each with its section's status and lines", () => {
    const files = parseBranchDiff({ diff: BINARY + DELETED + ADDED + MODIFIED, files: [A, NEW, OLD, LOGO] })

    expect(files.map((file) => [file.path, file.status, file.added, file.removed])).toEqual([
      ["src/a.ts", "modified", 1, 1],
      ["docs/new file.md", "added", 2, 0],
      ["old.py", "deleted", 0, 1],
      ["img/logo.png", "added", 0, 0],
    ])
    expect(files[0].patch.lines!.map((line) => line.kind)).toEqual(["hunk", "context", "removed", "added", "context"])
    expect(files[3].patch.lines).toBeNull()
  })

  it("keeps a file the diff was cut before, without lines", () => {
    const files = parseBranchDiff({ diff: MODIFIED, files: [A, counts("package-lock.json", 900, 20)] })

    expect(files.map((file) => [file.path, file.added, file.removed, file.patch.lines])).toEqual([
      ["src/a.ts", 1, 1, expect.any(Array)],
      ["package-lock.json", 900, 20, null],
    ])
  })

  it("has no files for an empty answer", () => {
    expect(parseBranchDiff({ diff: "", files: [] })).toEqual([])
  })

  it("keeps the parsed file of an unchanged one", () => {
    const before = parseBranchDiff({ diff: MODIFIED + ADDED, files: [A, NEW] })
    const after = parseBranchDiff({ diff: MODIFIED + ADDED.replace("+text", "+more"), files: [A, NEW] }, before)

    expect(after[0]).toBe(before[0])
    expect(after[1]).not.toBe(before[1])
    expect(after[1].patch.lines!.at(-1)!.text).toBe("more")
  })

  it("keeps the list itself for an equal answer", () => {
    const answer = { diff: MODIFIED + ADDED, files: [A, NEW] }
    const before = parseBranchDiff(answer)

    expect(parseBranchDiff(answer, before)).toBe(before)
  })

  it.each([
    ["changed", MODIFIED + ADDED.replace("+text", "+more"), [A, NEW], ["src/a.ts"]],
    ["removed", MODIFIED, [A], ["src/a.ts"]],
    ["reordered", MODIFIED + ADDED, [NEW, A], ["docs/new file.md", "src/a.ts"]],
  ])("gives a new list with the unchanged files' objects when a file is %s", (_, text, changedFiles, unchangedPaths) => {
    const before = parseBranchDiff({ diff: MODIFIED + ADDED, files: [A, NEW] })
    const after = parseBranchDiff({ diff: text, files: changedFiles }, before)

    expect(after).not.toBe(before)
    expect(after.filter((file) => before.includes(file)).map((file) => file.path)).toEqual(unchangedPaths)
  })
})

/** An answer with one file per section of `text`. */
const diff = (text: string): BranchChanges => ({ base: "abc", diff: text, files: [...text.matchAll(/^diff --git a\/(\S+) /gm)].map(([, path]) => counts(path, 1, 1)) })

function renderDiff(isEnabled = true) {
  return renderHook((props) => useBranchDiff(read, props.revision, props.isEnabled), { initialProps: { revision: 0, isEnabled } })
}

/** A read that answers when told to. */
function pendingRead() {
  const { promise, resolve } = Promise.withResolvers<BranchChanges>()
  read.mockReturnValueOnce(promise)
  return resolve
}

describe("useBranchDiff", () => {
  it("reads the diff on mount and again when the revision changes, keeping the shown files meanwhile", async () => {
    read.mockResolvedValueOnce(diff(MODIFIED))
    const hook = renderDiff()
    expect(hook.result.current.files).toBeUndefined()
    await waitFor(() => expect(hook.result.current.files).toHaveLength(1))
    expect(read).toHaveBeenCalledTimes(1)

    const answer = pendingRead()
    hook.rerender({ revision: 4, isEnabled: true })
    await waitFor(() => expect(read).toHaveBeenCalledTimes(2))
    expect(hook.result.current.files).toHaveLength(1)

    answer(diff(MODIFIED + ADDED))
    await waitFor(() => expect(hook.result.current.files).toHaveLength(2))

    hook.rerender({ revision: 4, isEnabled: true })
    expect(read).toHaveBeenCalledTimes(2)
  })

  it("reads nothing while disabled, holding the files read last", async () => {
    read.mockResolvedValue(diff(MODIFIED))
    const hook = renderDiff(false)
    expect(hook.result.current).toEqual({ files: undefined, error: "" })
    expect(read).not.toHaveBeenCalled()

    hook.rerender({ revision: 0, isEnabled: true })
    await waitFor(() => expect(hook.result.current.files).toHaveLength(1))

    hook.rerender({ revision: 1, isEnabled: false })
    expect(hook.result.current.files).toHaveLength(1)
    hook.rerender({ revision: 0, isEnabled: true })
    expect(read).toHaveBeenCalledTimes(1)
  })

  it("drops an older answer that arrives late", async () => {
    const answerFirst = pendingRead()
    const answerSecond = pendingRead()
    const hook = renderDiff()

    hook.rerender({ revision: 1, isEnabled: true })
    answerSecond(diff(MODIFIED + ADDED))
    await waitFor(() => expect(hook.result.current.files).toHaveLength(2))

    answerFirst(diff(MODIFIED))
    await Promise.resolve()
    expect(hook.result.current.files).toHaveLength(2)
  })

  it("shows an answer although a newer read is already under way", async () => {
    const answerFirst = pendingRead()
    pendingRead()
    const hook = renderDiff()

    hook.rerender({ revision: 1, isEnabled: true })
    answerFirst(diff(MODIFIED))
    await waitFor(() => expect(hook.result.current.files).toHaveLength(1))
  })

  it("drops the files of the former diff when another one is read, also when that fails", async () => {
    read.mockResolvedValueOnce(diff(MODIFIED))
    const otherRead = Promise.withResolvers<BranchChanges>()
    const other = () => otherRead.promise
    const hook = renderHook((props) => useBranchDiff(props.read, 0, true), { initialProps: { read: read as () => Promise<BranchChanges> } })
    await waitFor(() => expect(hook.result.current.files).toHaveLength(1))

    hook.rerender({ read: other })
    expect(hook.result.current.files).toBeUndefined()
    otherRead.reject(new Error("the start commit is gone"))
    await waitFor(() => expect(hook.result.current).toEqual({ files: [], error: "the start commit is gone" }))
  })

  it("reports a failed read and keeps the files it has", async () => {
    read.mockResolvedValueOnce(diff(MODIFIED)).mockRejectedValueOnce(new Error("the worktree of task t1 is gone (/w/t1)"))
    const hook = renderDiff()
    await waitFor(() => expect(hook.result.current.files).toHaveLength(1))

    hook.rerender({ revision: 1, isEnabled: true })
    await waitFor(() => expect(hook.result.current.error).toBe("the worktree of task t1 is gone (/w/t1)"))
    expect(hook.result.current.files).toHaveLength(1)
  })
})

describe("useLiveBranchDiff", () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => { vi.useRealTimers() })

  const pass = (milliseconds: number) => act(async () => { await vi.advanceTimersByTimeAsync(milliseconds) })
  async function renderLive() {
    const hook = renderHook((isShown: boolean) => useLiveBranchDiff(read, "/w", isShown), { initialProps: true })
    await pass(0)
    return hook
  }
  /** Second by second: React renders once per step, however many polls it holds. */
  async function readsWithin(seconds: number) {
    const before = read.mock.calls.length
    for (let second = 0; second < seconds; second++) await pass(1000)
    return read.mock.calls.length - before
  }

  it("polls a checkout nobody watches until a change is reported again", async () => {
    read.mockResolvedValue(diff(MODIFIED))
    await renderLive()
    expect(await readsWithin(10)).toBe(0)
    act(() => watch.onUnwatched())
    expect(await readsWithin(10)).toBeGreaterThan(3)
    act(() => watch.onChange())
    await pass(0)
    expect(await readsWithin(10)).toBe(0)
  })

  it("repeats a failed read until one succeeds", async () => {
    read.mockRejectedValueOnce(new Error("busy")).mockRejectedValueOnce(new Error("busy")).mockResolvedValue(diff(MODIFIED))
    const hook = await renderLive()
    await readsWithin(10)
    expect(hook.result.current).toMatchObject({ error: "", files: [{ path: "src/a.ts" }] })
    expect(await readsWithin(10)).toBe(0)
  })

  it("reads again when it shows after being hidden", async () => {
    read.mockResolvedValue(diff(MODIFIED))
    const hook = await renderLive()
    hook.rerender(false)
    expect(await readsWithin(10)).toBe(0)
    hook.rerender(true)
    await pass(0)
    expect(read).toHaveBeenCalledTimes(2)
  })

  it("reads nothing in an app tab behind another one, and once when that comes to the front", async () => {
    read.mockResolvedValue(diff(MODIFIED))
    let isActive = true
    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(TabContext.Provider, { value: { isActive, tab: { id: "a" } } as TabContextValue }, children)
    const hook = renderHook(() => useLiveBranchDiff(read, "/w", true), { wrapper })
    await pass(0)
    expect(read).toHaveBeenCalledTimes(1)

    isActive = false
    hook.rerender()
    act(() => watch.onChange())
    expect(await readsWithin(10)).toBe(0)

    isActive = true
    hook.rerender()
    await pass(0)
    expect(read).toHaveBeenCalledTimes(2)
  })

  it("never reads twice at once: changes during a read share one more, and its own answer shows", async () => {
    const answer = pendingRead()
    read.mockResolvedValue(diff(MODIFIED + ADDED))
    const hook = await renderLive()
    for (let change = 0; change < 3; change++) {
      act(() => watch.onChange())
      await pass(0)
    }
    expect(read).toHaveBeenCalledTimes(1)
    answer(diff(MODIFIED))
    await pass(0)
    expect(read).toHaveBeenCalledTimes(2)
    expect(hook.result.current.files).toHaveLength(2)
  })
})
