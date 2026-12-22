/** The Memory window lists topics with their descriptors, opens a topic's facts and writes hand edits as the plugin's edits. */
import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { useMemoryLibrary, WINDOW_EDIT_REASON } from "@/features/memory/useMemoryLibrary"
import type { TopicEdit, TopicFact, TopicNode } from "@/lib/domain/memory"

const api = vi.hoisted(() => ({
  topicTree: vi.fn(),
  readTopic: vi.fn(),
  editTopics: vi.fn(),
}))
vi.mock("@/lib/client/api", () => api)
const undo = vi.hoisted(() => ({
  schedule: vi.fn((_key: string, _label: string, run: () => Promise<void>) => { void run() }),
  pending: vi.fn<(key: string) => boolean>(() => false),
}))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => undo }))

const WHY = WINDOW_EDIT_REASON
const fact = (id: string, text: string, at: string): TopicFact => ({ id, text, at, by: "user", why: "told" })
const node = (path: string, descriptor: string, factCount: number, children: TopicNode[] = []): TopicNode => ({ path, descriptor, factCount, children })
const TREE = [node("coding", "How the user codes", 0, [node("coding/python", "Python habits", 2)])]

beforeEach(() => {
  vi.clearAllMocks()
  api.topicTree.mockResolvedValue(TREE)
  api.readTopic.mockResolvedValue({
    path: "coding/python",
    descriptor: "Python habits",
    facts: [fact("a1", "uses uv", "2026-01-01T00:00:00Z"), fact("b2", "prefers ruff", "2026-01-02T00:00:00Z")],
  })
  api.editTopics.mockImplementation(async (edits: TopicEdit[]) => edits.map((edit) => edit.op === "add" ? { ok: true, id: "n3w" } : { ok: true }))
})

async function openPython() {
  const hook = renderHook(() => useMemoryLibrary())
  await waitFor(() => expect(hook.result.current.tree).not.toBeNull())
  act(() => hook.result.current.openTopic("coding/python"))
  await waitFor(() => expect(hook.result.current.page).not.toBeNull())
  return hook
}

const shownFacts = (page: ReturnType<typeof useMemoryLibrary>["page"]) => page?.facts.map((f) => f.text) ?? null

it("lists the topic tree with each topic's descriptor", async () => {
  const { result } = renderHook(() => useMemoryLibrary())
  await waitFor(() => expect(result.current.tree).not.toBeNull())

  expect(api.topicTree).toHaveBeenCalledWith()
  expect(result.current.tree).toEqual(TREE)
})

it("opens a topic with its facts, newest change first", async () => {
  const { result } = await openPython()

  expect(api.readTopic).toHaveBeenCalledWith("coding/python")
  expect(result.current.page?.descriptor).toBe("Python habits")
  expect(shownFacts(result.current.page)).toEqual(["prefers ruff", "uses uv"])
})

it("writes a new topic as a create edit, shows it at once and reads the tree again", async () => {
  const { result } = renderHook(() => useMemoryLibrary())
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
  act(() => result.current.update("a1", "uses uv always"))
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
  act(() => result.current.update(localId, "likes pytest a lot"))

  await waitFor(() => expect(api.editTopics).toHaveBeenCalledTimes(2))
  expect(api.editTopics).toHaveBeenLastCalledWith([
    { op: "update", topic: "coding/python", id: "n3w", text: "likes pytest a lot", why: WHY, expect: "likes pytest" },
  ])
})

it("shows a failed edit's message as the window's error", async () => {
  const { result } = await openPython()
  api.editTopics.mockResolvedValueOnce([{ ok: false, code: "conflict", message: "the fact changed meanwhile" }])

  act(() => result.current.update("a1", "uses uv always"))

  await waitFor(() => expect(result.current.error).toBe("Could not save memory: the fact changed meanwhile"))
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
