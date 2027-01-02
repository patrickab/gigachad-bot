import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { TEXT_CODEC, useRootFileDocument, type DocumentCodec } from "@/hooks/useRootFileDocument"
import { announceFileChange, ApiError, architectureResource, writeReference, type ChangeEvent } from "@/lib/client"

const feed = vi.hoisted(() => ({ listeners: new Set<(event: ChangeEvent) => void>() }))
vi.mock("@/lib/client/streams/changes", () => ({
  syncCursorReady: () => Promise.resolve(),
  subscribeToChanges: (listener: (event: ChangeEvent) => void) => {
    feed.listeners.add(listener)
    return () => { feed.listeners.delete(listener) }
  },
}))
vi.mock("@/lib/client/streams/fileWatch", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/streams/fileWatch")>(),
  watchFiles: () => () => {},
}))

const NOTE = "note/x.md"
const DOCUMENT_KEYS = [NOTE, "project/proj/document/x.md", "graph/proj/backend/api.c4"]
const WORKSPACE = { created: [], folder: null, model: { errors: [], unreadableLayouts: [], kinds: [], elements: [], views: [], tree: [] } }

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
  await waitFor(() => expect(result.current.value).toBe("original"))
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

it("writes a file that is gone anew only with a second save by the user, after any number of automatic ones", async () => {
  let onDisk: string | null = null
  const writeGone = async (text: string, base: string) => {
    if (onDisk === null && base !== "") throw new ApiError("gone", 409, "file_gone")
    onDisk = text
  }
  const { result } = renderHook(() => useRootFileDocument({ path: NOTE, codec: TEXT_CODEC, write: writeGone, blankWhenMissing: false }))
  await waitFor(() => expect(result.current.value).toBe("original"))

  act(() => result.current.setValue("mine"))
  const refusedSave = (isAutomatic: boolean) => act(() => expect(result.current.persist("mine", isAutomatic)).rejects.toThrow("gone"))
  await refusedSave(true)
  await refusedSave(true)
  await refusedSave(false)
  await refusedSave(true)
  expect(onDisk).toBeNull()
  expect(result.current.value).toBe("mine")

  await act(() => result.current.persist("mine"))
  expect(onDisk).toBe("mine")
  expect(result.current.hasUnsavedEdit()).toBe(false)
})

describe("with several files on disk", () => {
  const FIRST = "/work/first.md"
  const SECOND = "/work/second.md"
  /** The text of each file, or the status its read is refused with. */
  const files = new Map<string, string | number>()
  let writes: { path: string; text: string; base: string }[] = []
  /** Holds the reads of a file until resolved. */
  const heldReads = new Map<string, Promise<void>>()
  /** What the store does instead of taking the next write. */
  let interceptWrite: (() => Promise<void>) | null = null

  beforeEach(() => {
    files.clear()
    files.set(FIRST, "first").set(SECOND, "second")
    heldReads.clear()
    writes = []
    interceptWrite = null
    vi.stubGlobal("fetch", (async (url) => {
      const path = new URL(String(url), "http://backend").searchParams.get("path")!
      await heldReads.get(path)
      const held = files.get(path) ?? 404
      return typeof held === "number" ? Response.json({ detail: "refused" }, { status: held }) : Response.json({ content: held })
    }) satisfies typeof fetch)
  })

  function open({ onFollowedAt, ...options }: { codec?: DocumentCodec<string>; followsRename?: boolean; onFollowedAt?: (shownPath: string, text: string) => void } = {}) {
    return renderHook(({ path }) => useRootFileDocument({
      codec: TEXT_CODEC, blankWhenMissing: false, ...options, path,
      onFollowed: (text) => onFollowedAt?.(path, text),
      write: async (text, base) => {
        writes.push({ path, text, base })
        const intercept = interceptWrite
        interceptWrite = null
        await intercept?.()
        files.set(path, text)
      },
    }), { initialProps: { path: FIRST } })
  }

  async function openFirst(options?: Parameters<typeof open>[0]) {
    const hook = open(options)
    await waitFor(() => expect(hook.result.current.value).toBe("first"))
    return hook
  }

  const settle = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)) })
  async function changeOnDisk(path: string, held: string | number) {
    files.set(path, held)
    act(() => announceFileChange(path))
    await settle()
  }

  it("a changed path shows and saves only the new file", async () => {
    const { result, rerender } = await openFirst()
    act(() => result.current.setValue("first, edited"))
    rerender({ path: SECOND })
    expect(result.current.value).toBeNull()
    await waitFor(() => expect(result.current.value).toBe("second"))

    act(() => result.current.setValue("second, edited"))
    await act(() => result.current.persist("second, edited"))
    expect(writes).toEqual([{ path: SECOND, text: "second, edited", base: "second" }])
  })

  it("a read of the left file that answers late does not reach the new one", async () => {
    const read = Promise.withResolvers<void>()
    heldReads.set(FIRST, read.promise)
    const { result, rerender } = open()
    rerender({ path: SECOND })
    await waitFor(() => expect(result.current.value).toBe("second"))
    read.resolve()
    await settle()
    expect(result.current.value).toBe("second")
  })

  it("a followed change of the left file does not reach the callback of the new one", async () => {
    const onFollowedAt = vi.fn()
    const { result, rerender } = await openFirst({ onFollowedAt })
    const read = Promise.withResolvers<void>()
    heldReads.set(FIRST, read.promise)
    await changeOnDisk(FIRST, "theirs")
    rerender({ path: SECOND })
    await waitFor(() => expect(result.current.value).toBe("second"))
    read.resolve()
    await settle()
    expect(onFollowedAt).not.toHaveBeenCalled()
  })

  it("a refused save of the left file does not reach the callback of the new one", async () => {
    const onFollowedAt = vi.fn()
    const { result, rerender } = await openFirst({ onFollowedAt })
    interceptWrite = async () => {
      files.set(FIRST, "theirs")
      throw new ApiError("changed elsewhere", 409)
    }
    const { persist } = result.current
    rerender({ path: SECOND })
    await act(() => expect(persist("mine")).rejects.toThrow("changed elsewhere"))
    await settle()
    expect(onFollowedAt).not.toHaveBeenCalled()
  })

  it("a followed change of a renamed file reaches the callback", async () => {
    const onFollowedAt = vi.fn()
    const { rerender } = await openFirst({ followsRename: true, onFollowedAt })
    rerender({ path: SECOND })
    await changeOnDisk(SECOND, "theirs")
    expect(onFollowedAt.mock.calls).toEqual([[SECOND, "theirs"]])
  })

  it("an edit whose save was refused is back with its path, and replaces only the text that refused it", async () => {
    const { result, rerender } = await openFirst()
    act(() => result.current.setValue("mine"))
    interceptWrite = async () => {
      files.set(FIRST, "theirs")
      throw new ApiError("changed elsewhere", 409)
    }
    const { persist } = result.current
    rerender({ path: SECOND })
    await act(() => expect(persist("mine")).rejects.toThrow("changed elsewhere"))
    await waitFor(() => expect(result.current.value).toBe("second"))

    rerender({ path: FIRST })
    await settle()
    expect(result.current.value).toBe("mine")
    await act(() => result.current.persist("mine"))
    expect(writes.at(-1)).toEqual({ path: FIRST, text: "mine", base: "theirs" })
  })

  it("a document that follows its rename keeps its value, and reads and saves at the new path", async () => {
    const { result, rerender } = await openFirst({ followsRename: true })
    files.set(SECOND, "first")
    files.delete(FIRST)
    rerender({ path: SECOND })
    expect(result.current.value).toBe("first")
    await act(() => result.current.persist("edited"))
    expect(writes).toEqual([{ path: SECOND, text: "edited", base: "first" }])
    await changeOnDisk(SECOND, "theirs")
    expect(result.current.value).toBe("theirs")
  })

  it("nothing is written while the load error stands", async () => {
    files.set(FIRST, 500)
    const { result } = open()
    await waitFor(() => expect(result.current.loadError).toBe("failed"))
    const saves = [
      () => result.current.persist("blank"),
      () => result.current.persistFrom(() => "blank"),
      () => result.current.saveFromNeovim("blank", ""),
    ]
    for (const save of saves) await act(() => expect(save()).rejects.toThrow("nothing was saved"))
    expect(writes).toEqual([])

    files.set(FIRST, "first")
    await act(() => result.current.reload())
    expect(result.current.loadError).toBeNull()
    await act(() => result.current.persist("edited"))
    expect(writes).toEqual([{ path: FIRST, text: "edited", base: "first" }])
  })

  it("Neovim's text is still saved after a later read failed", async () => {
    const { result } = await openFirst()
    await changeOnDisk(FIRST, 500)
    expect(result.current.loadError).toBe("failed")
    await act(() => result.current.saveFromNeovim("edited", "first"))
    expect(writes).toEqual([{ path: FIRST, text: "edited", base: "first" }])
    expect(result.current.loadError).toBeNull()
  })

  it.each([
    [403, "forbidden"],
    [500, "failed"],
    [404, null],
  ])("a followed change whose read answers %i gives the load error %s", async (status, loadError) => {
    const { result } = await openFirst()
    await changeOnDisk(FIRST, status)
    expect(result.current.loadError).toBe(loadError)
    await changeOnDisk(FIRST, "theirs")
    expect(result.current.loadError).toBeNull()
    expect(result.current.value).toBe("theirs")
  })

  it("a followed change that cannot be applied shows the failure", async () => {
    const parse = (text: string) => {
      if (text === "broken") throw new SyntaxError("not readable")
      return text
    }
    const { result } = await openFirst({ codec: { ...TEXT_CODEC, parse } })
    await changeOnDisk(FIRST, "broken")
    expect(result.current.loadError).toBe("failed")
  })

  it("an unsaved edit stays shown through a followed change that is refused", async () => {
    const { result } = await openFirst()
    act(() => result.current.setValue("mine"))
    await changeOnDisk(FIRST, 403)
    expect(result.current.value).toBe("mine")
    expect(result.current.loadError).toBeNull()
  })
})
