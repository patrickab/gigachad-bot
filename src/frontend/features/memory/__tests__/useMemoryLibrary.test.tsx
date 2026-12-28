/** A memory library lists topics with their descriptors, opens a topic's facts and writes hand edits as the plugin's edits. */
import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useMemoryLibrary, WINDOW_EDIT_REASON, writeError } from "@/features/memory/useMemoryLibrary"
import type { TopicEdit, TopicFact, TopicNode } from "@/lib/domain/memory"

const api = vi.hoisted(() => ({
  topicTree: vi.fn(),
  readTopic: vi.fn(),
  editTopics: vi.fn(),
}))
const SOURCE = { tree: () => api.topicTree(), read: api.readTopic, edit: api.editTopics }
const undo = vi.hoisted(() => ({
  schedule: vi.fn((_key: string, _label: string, run: () => Promise<void>) => { void run() }),
  pending: vi.fn<(key: string) => boolean>(() => false),
}))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => undo }))

const WHY = WINDOW_EDIT_REASON
const fact = (id: string, text: string, at: string): TopicFact => ({ id, text, at, by: "user", why: "told" })
const node = (path: string, descriptor: string, factCount: number, children: TopicNode[] = []): TopicNode => ({ path, descriptor, factCount, pinned: false, children })
const TREE = [node("coding", "How the user codes", 0, [node("coding/python", "Python habits", 2)])]

beforeEach(() => {
  vi.clearAllMocks()
  writeError.set(null)
  api.topicTree.mockResolvedValue(TREE)
  api.readTopic.mockResolvedValue({
    path: "coding/python",
    descriptor: "Python habits",
    facts: [fact("a1", "uses uv", "2026-01-01T00:00:00Z"), fact("b2", "prefers ruff", "2026-01-02T00:00:00Z")],
  })
  api.editTopics.mockImplementation(async (edits: TopicEdit[]) => edits.map((edit) => edit.op === "add" ? { ok: true, id: "n3w" } : { ok: true }))
})

async function openPython() {
  const hook = renderHook(() => useMemoryLibrary(SOURCE, "coding/python", true))
  await waitFor(() => expect(hook.result.current.page).not.toBeNull())
  return hook
}

const shownFacts = (page: ReturnType<typeof useMemoryLibrary>["page"]) => page?.facts.map((f) => f.text) ?? null

it("opens a topic with its facts, newest change first", async () => {
  const { result } = await openPython()

  expect(api.readTopic).toHaveBeenCalledWith("coding/python")
  expect(result.current.page?.descriptor).toBe("Python habits")
  expect(shownFacts(result.current.page)).toEqual(["prefers ruff", "uses uv"])
})

it("writes a new topic as a create edit, shows it at once and reads the tree again", async () => {
  const { result } = renderHook(() => useMemoryLibrary(SOURCE, null, true))
  await waitFor(() => expect(result.current.tree).not.toBeNull())

  act(() => result.current.createTopic("coding/rust", "Rust habits"))

  expect(result.current.tree?.[0]?.children.map((child) => [child.path, child.descriptor])).toEqual([
    ["coding/python", "Python habits"], ["coding/rust", "Rust habits"],
  ])
  await waitFor(() => expect(api.editTopics).toHaveBeenCalledWith([{ op: "create", topic: "coding/rust", descriptor: "Rust habits" }]))
  await waitFor(() => expect(api.topicTree).toHaveBeenCalledTimes(2))
})

it("writes add, update and remove as edits in order, the update expecting the text last seen", async () => {
  const { result } = await openPython()

  act(() => result.current.add("likes pytest"))
  expect(shownFacts(result.current.page)?.[0]).toBe("likes pytest")
  act(() => result.current.update("a1", "uses uv always", "uses uv"))
  expect(shownFacts(result.current.page)).toContain("uses uv always")
  act(() => result.current.remove("b2"))
  expect(shownFacts(result.current.page)).not.toContain("prefers ruff")

  await waitFor(() => expect(api.editTopics).toHaveBeenCalledTimes(3))
  expect(api.editTopics.mock.calls.map(([edits]) => edits)).toEqual([
    [{ op: "add", topic: "coding/python", text: "likes pytest", why: WHY }],
    [{ op: "update", topic: "coding/python", id: "a1", text: "uses uv always", why: WHY, expect: "uses uv" }],
    [{ op: "remove", topic: "coding/python", id: "b2", why: WHY }],
  ])
  expect(undo.schedule).toHaveBeenCalledWith("memory-fact:coding/python:b2", "fact", expect.any(Function), expect.any(Function))
  await waitFor(() => expect(api.readTopic).toHaveBeenCalledTimes(2))
})

it("an edit of a fact added meanwhile uses the id its add stored", async () => {
  const { result } = await openPython()

  act(() => result.current.add("likes pytest"))
  const localId = result.current.page!.facts[0]!.id
  act(() => result.current.update(localId, "likes pytest a lot", "likes pytest"))

  await waitFor(() => expect(api.editTopics).toHaveBeenCalledTimes(2))
  expect(api.editTopics).toHaveBeenLastCalledWith([
    { op: "update", topic: "coding/python", id: "n3w", text: "likes pytest a lot", why: WHY, expect: "likes pytest" },
  ])
})

it("shows a failed edit's message as the window's error", async () => {
  const { result } = await openPython()
  api.editTopics.mockResolvedValueOnce([{ ok: false, code: "conflict", message: "the fact changed meanwhile" }])

  act(() => result.current.update("a1", "uses uv always", "uses uv"))

  await waitFor(() => expect(result.current.error).toBe("Could not save memory: the fact changed meanwhile"))
})

it("shows why an edit was refused also when its topic was left meanwhile, until dismissed", async () => {
  const { result, unmount } = await openPython()
  let refuse = (_results: unknown) => {}
  api.editTopics.mockReturnValueOnce(new Promise((resolve) => { refuse = resolve }))
  act(() => result.current.update("a1", "uses uv always", "uses uv"))
  unmount()

  const next = await openPython()
  await act(async () => refuse([{ ok: false, code: "conflict", message: "the fact changed meanwhile" }]))
  await waitFor(() => expect(next.result.current.error).toContain("the fact changed meanwhile"))
  act(() => next.result.current.dismissError())
  expect(next.result.current.error).toBeNull()
})

it("a read during the undo window keeps the removed fact hidden", async () => {
  const { result } = await openPython()
  undo.schedule.mockImplementationOnce(() => {})
  undo.pending.mockImplementation((key: string) => key === "memory-fact:coding/python:b2")

  act(() => result.current.remove("b2"))
  act(() => result.current.add("likes pytest"))

  await waitFor(() => expect(api.readTopic).toHaveBeenCalledTimes(2))
  await waitFor(() => expect(shownFacts(result.current.page)).toEqual(["uses uv"]))
})

describe("facts an agent writes meanwhile", () => {
  const read = (...facts: TopicFact[]) => ({ path: "coding/python", descriptor: "Python habits", facts })
  const old = fact("a1", "uses uv", "2026-01-01T00:00:00Z")
  const added = fact("c3", "likes ty", "2026-01-03T00:00:00Z")
  beforeEach(() => { vi.useFakeTimers() })
  afterEach(() => { vi.useRealTimers() })
  const pass = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))

  it("show while the topic can be seen, and are not read while it cannot", async () => {
    const { result, rerender } = renderHook(({ isShown }) => useMemoryLibrary(SOURCE, "coding/python", isShown), { initialProps: { isShown: true } })
    await pass(0)
    api.readTopic.mockResolvedValue(read(old, added))
    await pass(10_000)
    expect(shownFacts(result.current.page)).toEqual(["likes ty", "uses uv"])
    rerender({ isShown: false })
    const reads = api.readTopic.mock.calls.length
    await pass(60_000)
    expect(api.readTopic).toHaveBeenCalledTimes(reads)
  })

  it("do not take back an edit made while they were read", async () => {
    const { result } = renderHook(() => useMemoryLibrary(SOURCE, "coding/python", true))
    await pass(0)
    let answer = (_topic: ReturnType<typeof read>) => {}
    api.readTopic.mockImplementationOnce(() => new Promise((resolve) => { answer = resolve }))
    await pass(10_000)
    api.editTopics.mockImplementationOnce(() => new Promise(() => {}))
    act(() => result.current.update("a1", "uses uv always", "uses uv"))
    await act(async () => answer(read(old)))
    expect(shownFacts(result.current.page)).toContain("uses uv always")
  })
})
