// An open editor of a stored document follows what a chat attachment edit (`writeReference`) and other devices write to it.
// - The backend is a fake `fetch` holding one text, other devices are events on a faked change feed; the follow code is real
import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { TEXT_CODEC, useRootFileDocument } from "@/hooks/useRootFileDocument"
import { architectureResource, writeReference, type ChangeEvent } from "@/lib/client"

const feed = vi.hoisted(() => ({ listeners: new Set<(event: ChangeEvent) => void>() }))
vi.mock("@/lib/client/streams/changes", () => ({
  syncCursorReady: () => Promise.resolve(),
  subscribeToChanges: (listener: (event: ChangeEvent) => void) => {
    feed.listeners.add(listener)
    return () => { feed.listeners.delete(listener) }
  },
}))

const NOTE = "note/x.md"
const DOCUMENT_KEYS = [NOTE, "project/proj/document/x.md", "graph/proj/backend/api.c4"]
const WORKSPACE = { created: [], folder: null, model: { errors: [], kinds: [], elements: [], views: [], tree: [] } }

const store = { text: "", isFailing: false, reads: 0 }

const backend: typeof fetch = async (_url, init) => {
  if (init?.method === "GET") {
    store.reads += 1
    return store.isFailing ? Response.json({ detail: "unavailable" }, { status: 500 }) : Response.json({ content: store.text })
  }
  store.text = JSON.parse(String(init?.body)).content
  return Response.json(WORKSPACE)
}

const write = async (text: string) => { store.text = text }

async function openEditor(path: string, onFollowed?: (text: string) => void) {
  const { result } = renderHook(() => useRootFileDocument({ path, codec: TEXT_CODEC, write, blankWhenMissing: true, onFollowed }))
  await act(() => result.current.reload())
  expect(result.current.value).toBe("original")
  return result
}

async function changeOnOtherDevice(key: string) {
  const event: ChangeEvent = { seq: 1, resource_kind: "document", resource_key: key, version: 2, operation: "write", device_id: "other" }
  await act(async () => { for (const listener of feed.listeners) listener(event) })
}

beforeEach(() => {
  Object.assign(store, { text: "original", isFailing: false, reads: 0 })
  vi.stubGlobal("fetch", backend)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it.each(DOCUMENT_KEYS)("an attachment edit of %s reaches its unedited open editor", async (key) => {
  const editor = await openEditor(key)
  await act(() => writeReference(key, "edited in chat", "original"))
  await waitFor(() => expect(editor.current.value).toBe("edited in chat"))
})

it("an attachment edit of an architecture source updates the shared workspace", async () => {
  architectureResource("proj").set({ ...WORKSPACE, created: ["stale"] })
  await writeReference("graph/proj/backend/api.c4", "model {}", "original")
  expect(architectureResource("proj").get()).toEqual(WORKSPACE)
})

it("an editor with unsaved text keeps it through an attachment edit", async () => {
  const onFollowed = vi.fn()
  const editor = await openEditor(NOTE, onFollowed)
  act(() => editor.current.setValue("typed"))
  await act(() => writeReference(NOTE, "edited in chat", "original"))
  await waitFor(() => expect(onFollowed).toHaveBeenCalled())
  expect(editor.current.value).toBe("typed")
})

it("a change from another device arrives once", async () => {
  const onFollowed = vi.fn()
  const editor = await openEditor(NOTE, onFollowed)
  store.text = "theirs"
  store.reads = 0
  await changeOnOtherDevice(NOTE)
  await waitFor(() => expect(editor.current.value).toBe("theirs"))
  expect(onFollowed).toHaveBeenCalledTimes(1)
  expect(store.reads).toBe(1)
})

it("a stored change that cannot be read refuses saving until a later one is read", async () => {
  const editor = await openEditor(NOTE)
  store.isFailing = true
  await changeOnOtherDevice(NOTE)
  await waitFor(() => expect(editor.current.loadError).toBe("failed"))
  store.isFailing = false
  await changeOnOtherDevice(NOTE)
  await waitFor(() => expect(editor.current.loadError).toBeNull())
})
