// A notebook's file: loading it, saving edits and merging what others wrote.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, renderHook, screen } from "@testing-library/react"
import { ReplacedTexts } from "@/components/ui/ReplacedTexts"
import { ApiError } from "@/lib/client"
import { NOTEBOOK_SAVE_DELAY_MS, useNotebookFile } from "../useNotebookFile"
import { rejoinNotebook, serializeNotebook, type NotebookCellContent, type NotebookContent } from "../notebookSync"
import { FakeNotebook } from "./fakeNotebook"

// A file store the api calls read and write
const world = vi.hoisted(() => ({
  files: new Map<string, string>(),
  reads: [] as string[],
  writes: [] as { path: string; text: string }[],
  /** Holds every write open until resolved, to see what happens while one is in flight. */
  hold: null as null | (() => Promise<void>),
  failWrites: null as null | Error,
  failReads: null as null | Error,
  /** Runs as a write arrives: it may change the file first or throw. */
  beforeWrite: null as null | (() => void),
  changed: null as ((path: string) => void) | null,
}))
vi.mock("@/lib/client/api", async () => {
  const { ApiError } = await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")
  return {
    ApiError,
    loadFileViewerText: async (path: string) => {
      world.reads.push(path)
      if (world.failReads) throw world.failReads
      const text = world.files.get(path)
      if (text === undefined) throw new ApiError("missing", 404)
      return text
    },
    writeRootFile: async (path: string, text: string, base?: string) => {
      world.beforeWrite?.()
      if (world.failWrites) throw world.failWrites
      // The backend never merges a notebook
      const stored = world.files.get(path)
      if (base !== undefined && stored !== undefined && stored !== base && stored !== text) throw new ApiError("nothing was saved", 409)
      // The file changes when the write starts, its reply comes later
      world.files.set(path, text)
      world.writes.push({ path, text })
      await world.hold?.()
    },
  }
})
vi.mock("@/lib/client/streams/changes", () => ({ syncCursorReady: () => Promise.resolve(), subscribeToChanges: () => () => {} }))
vi.mock("@/hooks/useFollowFiles", () => ({
  useFollowFiles: (_files: readonly string[], onChange: (path: string) => void) => {
    world.changed = onChange
  },
}))

const PATH = "/work/analysis.ipynb"
const code = (id: string, source: string, extra: Partial<NotebookCellContent> = {}): NotebookCellContent => ({ cell_type: "code", id, source, metadata: {}, outputs: [], execution_count: null, ...extra })
const notebook = (...cells: NotebookCellContent[]): NotebookContent => ({ cells, metadata: { kernelspec: { name: "python3" } }, nbformat: 4, nbformat_minor: 5 })
/** The file text for `content` as an earlier save of Jupyter would have written it. */
const fileText = (content: NotebookContent) => serializeNotebook(content)

const START = notebook(code("a", "a = 1"), code("b", "b = 1"))

/** Run all timers and promises due within `ms`. */
const elapse = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
const settle = () => elapse(0)
/** Tell the hook the followed file changed, as the file watcher does. */
const announce = (path = PATH) => act(async () => { world.changed?.(path); await vi.advanceTimersByTimeAsync(0) })

async function open(path = PATH, content: NotebookContent = START) {
  world.files.set(path, fileText(content))
  const hook = renderHook(({ at }) => useNotebookFile(at), { initialProps: { at: path } })
  await settle()
  const model = new FakeNotebook(hook.result.current.initial as NotebookContent)
  act(() => hook.result.current.bindModel(model))
  return { hook, model }
}

beforeEach(() => {
  vi.useFakeTimers()
  world.files.clear()
  world.reads.length = 0
  world.writes.length = 0
  world.hold = null
  world.failWrites = null
  world.failReads = null
  world.beforeWrite = null
  world.changed = null
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe("load", () => {
  it("loads the notebook with its text as strings", async () => {
    world.files.set(PATH, fileText(START).replace('"a = 1"', '"a = 1\\n",\n    "a2"'))
    const { result } = renderHook(() => useNotebookFile(PATH))
    expect(result.current.initial).toBeNull()
    await settle()
    expect(result.current.error).toBeNull()
    expect(result.current.initial).toEqual(rejoinNotebook(JSON.parse(world.files.get(PATH) as string) as NotebookContent))
    expect(typeof result.current.initial?.cells[0].source).toBe("string")
  })

  it("loads a blank file as an empty notebook", async () => {
    world.files.set(PATH, "")
    const { result } = renderHook(() => useNotebookFile(PATH))
    await settle()
    expect(result.current.initial).toEqual({ cells: [], metadata: {}, nbformat: 4, nbformat_minor: 5 })
  })

  it("reports a file that cannot be read or is not a notebook, and loads again on reload", async () => {
    const { result } = renderHook(() => useNotebookFile(PATH))
    await settle()
    expect(result.current.initial).toBeNull()
    expect(result.current.error).toMatch(/no longer exists/)

    world.files.set(PATH, "{ not json")
    act(() => { result.current.reload() })
    await settle()
    expect(result.current.error).toMatch(/not a valid notebook/)

    world.files.set(PATH, fileText(START))
    act(() => { result.current.reload() })
    await settle()
    expect(result.current.error).toBeNull()
    expect(result.current.initial?.cells).toHaveLength(2)
  })
})

describe("save", () => {
  it("writes after the model has been quiet, in the file's style", async () => {
    const original = world.files.set(PATH, fileText(START)).get(PATH) as string
    const { model } = await open()
    model.edit(0, "a = 2")
    await elapse(NOTEBOOK_SAVE_DELAY_MS - 1)
    expect(world.writes).toHaveLength(0)
    await elapse(1)
    expect(world.writes).toHaveLength(1)
    expect(world.writes[0].path).toBe(PATH)
    expect(world.writes[0].text).toBe(original.replace('"a = 1"', '"a = 2"'))
  })

  it("restarts the wait on every change", async () => {
    const { model } = await open()
    model.edit(0, "a = 2")
    await elapse(NOTEBOOK_SAVE_DELAY_MS - 100)
    model.edit(0, "a = 3")
    await elapse(NOTEBOOK_SAVE_DELAY_MS - 100)
    expect(world.writes).toHaveLength(0)
    await elapse(100)
    expect(world.writes).toHaveLength(1)
    expect(world.writes[0].text).toContain('"a = 3"')
  })

  it("does not write when the model holds what the file holds", async () => {
    const { model } = await open()
    model.edit(0, "a = 1")
    model.setMetadata("kernelspec", { name: "python3" })
    await elapse(NOTEBOOK_SAVE_DELAY_MS * 2)
    expect(world.writes).toHaveLength(0)
  })

  it("does not write what the library added to the model", async () => {
    world.files.set(PATH, fileText(START))
    const hook = renderHook(() => useNotebookFile(PATH))
    await settle()
    const model = new FakeNotebook(hook.result.current.initial as NotebookContent, { injectEditable: true })
    act(() => hook.result.current.bindModel(model))
    model.edit(1, "b = 1")
    await elapse(NOTEBOOK_SAVE_DELAY_MS * 2)
    expect(world.writes).toHaveLength(0)
    model.edit(1, "b = 2")
    await elapse(NOTEBOOK_SAVE_DELAY_MS)
    expect(world.writes).toHaveLength(1)
    expect(world.writes[0].text).not.toContain("editable")
  })

  it("writes at once on save() and not again for the same change", async () => {
    const { hook, model } = await open()
    model.edit(0, "a = 2")
    await act(() => hook.result.current.save())
    expect(world.writes).toHaveLength(1)
    await elapse(NOTEBOOK_SAVE_DELAY_MS * 2)
    expect(world.writes).toHaveLength(1)
  })

  it("never writes an older save after a newer one", async () => {
    const held = Promise.withResolvers<void>()
    world.hold = () => held.promise
    const { hook, model } = await open()
    model.edit(0, "first")
    const first = hook.result.current.save()
    await settle()
    model.edit(0, "second")
    const second = hook.result.current.save()
    await settle()
    expect(world.writes.map((write) => write.text.includes('"first"'))).toEqual([true])
    world.hold = null
    await act(async () => { held.resolve(); await first; await second })
    expect(world.writes).toHaveLength(2)
    expect(world.writes[1].text).toContain('"second"')
  })

  it("reports a failed save() as saveError until a save works", async () => {
    const { hook, model } = await open()
    model.edit(0, "a = 2")
    world.failWrites = new Error("disk full")
    await act(() => hook.result.current.save())
    expect(hook.result.current.saveError).toBe("disk full")
    world.failWrites = null
    await act(() => hook.result.current.save())
    expect(hook.result.current.saveError).toBeNull()
    expect(world.writes).toHaveLength(1)
  })

  it("reports a failed autosave and writes the change on the next one", async () => {
    const { hook, model } = await open()
    world.failWrites = new Error("offline")
    model.edit(0, "a = 2")
    await elapse(NOTEBOOK_SAVE_DELAY_MS)
    expect(hook.result.current.saveError).toBe("offline")
    world.failWrites = null
    model.edit(1, "b = 2")
    await elapse(NOTEBOOK_SAVE_DELAY_MS)
    expect(hook.result.current.saveError).toBeNull()
    expect(world.writes[0].text).toContain('"a = 2"')
    expect(world.writes[0].text).toContain('"b = 2"')
  })

  it("merges a change that refused a save into the notebook and saves both", async () => {
    const { hook, model } = await open()
    model.edit(1, "b = typed")
    world.files.set(PATH, fileText(notebook(code("a", "a = agent"), code("b", "b = 1"))))
    await elapse(NOTEBOOK_SAVE_DELAY_MS)

    expect(model.cells.map((cell) => cell.source)).toEqual(["a = agent", "b = typed"])
    expect(world.files.get(PATH)).toBe(fileText(notebook(code("a", "a = agent"), code("b", "b = typed"))))
    expect(hook.result.current.saveError).toBeNull()
  })

  it("saves what is pending when the model goes away", async () => {
    const { hook, model } = await open()
    model.edit(0, "a = 2")
    act(() => hook.result.current.bindModel(null))
    await settle()
    expect(world.writes).toHaveLength(1)
    model.edit(0, "a = 3")
    await elapse(NOTEBOOK_SAVE_DELAY_MS * 2)
    expect(world.writes).toHaveLength(1)
  })

  it.each([
    ["no model follows", false],
    ["another model follows", true],
  ])("does not overwrite a change on disk whose read was queued when the model went away and %s", async (_case, isReplaced) => {
    const { hook, model } = await open()
    const successor = new FakeNotebook(hook.result.current.initial as NotebookContent)
    const agentText = fileText(notebook(code("a", "a = agent"), code("b", "b = 1")))
    model.edit(1, "b = typed")
    world.files.set(PATH, agentText)
    act(() => {
      world.changed?.(PATH)
      hook.result.current.bindModel(null)
      if (isReplaced) hook.result.current.bindModel(successor)
    })
    await settle()
    expect(world.files.get(PATH)).toBe(agentText)
    expect(hook.result.current.saveError).toMatch(/changed on disk/)
  })

  it("saves the last edits of a model that goes away with two saves waiting for the read of a reformatted file", async () => {
    const { hook, model } = await open()
    world.files.set(PATH, JSON.stringify(START))
    const saves: Promise<boolean>[] = []
    act(() => {
      world.changed?.(PATH)
      model.edit(0, "a = 2")
      saves.push(hook.result.current.save())
      model.edit(1, "b = 2")
      saves.push(hook.result.current.save())
      hook.result.current.bindModel(null)
    })
    await settle()
    expect(await Promise.all(saves)).toEqual([true, true])
    expect(JSON.parse(world.files.get(PATH) as string)).toEqual(notebook(code("a", "a = 2"), code("b", "b = 2")))
    expect(hook.result.current.saveError).toBeNull()
  })

  it("saves edits made during an open save when the model goes away", async () => {
    const write = Promise.withResolvers<void>()
    world.hold = () => write.promise
    const { hook, model } = await open()
    model.edit(0, "a = 2")
    await elapse(NOTEBOOK_SAVE_DELAY_MS)
    model.edit(1, "b = 2")
    act(() => {
      world.changed?.(PATH)
      hook.result.current.bindModel(null)
    })
    write.resolve()
    await settle()
    expect(world.files.get(PATH)).toBe(fileText(notebook(code("a", "a = 2"), code("b", "b = 2"))))
    expect(hook.result.current.saveError).toBeNull()
  })

  it.each([
    ["saves", "the text the model knows", START, "b = typed", null],
    ["refuses", "another text", notebook(code("a", "a = agent"), code("b", "b = 1")), "b = 1", expect.stringMatching(/changed on disk/)],
  ])("%s the edits of a model that goes away after a failed read when the file holds %s", async (_outcome, _held, held, savedSource, saveError) => {
    const { hook, model } = await open()
    model.edit(1, "b = typed")
    world.failReads = new ApiError("unavailable", 500)
    await announce()
    world.failReads = null
    world.files.set(PATH, fileText(held))
    act(() => hook.result.current.bindModel(null))
    await settle()
    expect(world.files.get(PATH)).toBe(fileText(notebook(held.cells[0], code("b", savedSource))))
    expect(hook.result.current.saveError).toEqual(saveError)
  })

  it("saves what is pending when the tab closes", async () => {
    const { hook, model } = await open()
    model.edit(0, "a = 2")
    hook.unmount()
    await settle()
    expect(world.writes).toHaveLength(1)
  })
})

describe("close", () => {
  /** What the app-wide messages say and offer. They outlive a test, so each is closed. */
  async function takeMessages() {
    render(<ReplacedTexts />)
    const messages = screen.queryAllByRole("status").map((message) => ({
      title: message.querySelector("span")?.textContent,
      text: message.querySelector("pre")?.textContent ?? null,
    }))
    for (const button of screen.queryAllByRole("button", { name: "Close message" })) fireEvent.click(button)
    return messages
  }
  const REPLACED = "Your text in analysis.ipynb was replaced by a newer change"
  const UNSAVED = "Your last changes to analysis.ipynb could not be saved"
  const BASE = notebook(code("a", "a = 1\nshared = 1\nend = 1"), code("b", "b = 1"))
  const TYPED = "a = typed\nshared = 1\nend = 1"
  const withCells = (a: string, b: string) => fileText(notebook(code("a", a), code("b", b)))

  it.each([
    {
      name: "another cell changed on disk: both changes are stored",
      disk: withCells("a = 1\nshared = 1\nend = 1", "b = agent"),
      stored: withCells(TYPED, "b = agent"),
      messages: [],
    },
    {
      name: "the same cell changed on disk: the file wins and the typed line is offered",
      disk: withCells("a = agent\nshared = 1\nend = agent", "b = 1"),
      messages: [{ title: REPLACED, text: "a = typed" }],
    },
    {
      name: "the edited cell was removed on disk",
      disk: fileText(notebook(code("b", "b = 1"))),
      messages: [{ title: REPLACED, text: "a = typed" }],
    },
    {
      name: "the file is half written",
      disk: '{"cells": [',
      messages: [{ title: UNSAVED, text: "a = typed" }],
    },
    {
      name: "the changed file cannot be read",
      disk: withCells("a = agent", "b = 1"),
      failReads: new ApiError("refused", 403),
      messages: [{ title: UNSAVED, text: "a = typed" }],
    },
    {
      name: "the file cannot be written",
      disk: fileText(BASE),
      failWrites: new Error("disk full"),
      messages: [{ title: UNSAVED, text: "a = typed" }],
    },
  ])("$name", async ({ disk, stored = disk, failReads = null, failWrites = null, messages }) => {
    const { hook, model } = await open(PATH, BASE)
    model.edit(0, TYPED)
    world.files.set(PATH, disk)
    Object.assign(world, { failReads, failWrites })
    hook.unmount()
    await settle()
    expect(world.files.get(PATH)).toBe(stored)
    expect(await takeMessages()).toEqual(messages)
  })

  it("tells that an output stayed unsaved, without a text to copy", async () => {
    const { hook, model } = await open()
    model.cells[0].setOutputs([{ output_type: "stream", name: "stdout", text: "hi\n" }])
    world.failWrites = new Error("disk full")
    hook.unmount()
    await settle()
    expect(await takeMessages()).toEqual([{ title: UNSAVED, text: null }])
  })

  it.each([
    ["is offered when it fails again", true, "a = 1", [{ title: UNSAVED, text: "a = typed" }]],
    ["is stored when it works now", false, "a = typed", []],
  ])("saves again what a save before the close could not store, which %s", async (_outcome, isStillFailing, source, messages) => {
    const { hook, model } = await open()
    model.edit(0, "a = typed")
    world.failWrites = new Error("offline")
    await elapse(NOTEBOOK_SAVE_DELAY_MS)
    expect(hook.result.current.saveError).toBe("offline")
    if (!isStillFailing) world.failWrites = null
    hook.unmount()
    await settle()
    expect(world.files.get(PATH)).toBe(withCells(source, "b = 1"))
    expect(await takeMessages()).toEqual(messages)
  })

  it("offers the text once when a running save and the one of the close both fail", async () => {
    const held = Promise.withResolvers<void>()
    world.hold = () => held.promise
    const { hook, model } = await open()
    model.edit(0, "a = typed")
    await elapse(NOTEBOOK_SAVE_DELAY_MS)
    model.edit(1, "b = typed")
    hook.unmount()
    world.files.set(PATH, fileText(START))
    world.failWrites = new Error("offline")
    held.reject(new Error("offline"))
    await settle()
    expect(await takeMessages()).toEqual([{ title: UNSAVED, text: "a = typed\n\nb = typed" }])
  })

  it("shows no message when the save its merge scheduled stores what two refused writes could not", async () => {
    const { hook, model } = await open()
    const outsideTexts = [withCells("a = 1", "b = agent"), withCells("a = 1", "b = agent again")]
    world.beforeWrite = () => {
      const outsideText = outsideTexts.shift()
      if (outsideText) world.files.set(PATH, outsideText)
    }
    model.edit(0, "a = typed")
    hook.unmount()
    await elapse(NOTEBOOK_SAVE_DELAY_MS * 2)
    expect(world.files.get(PATH)).toBe(withCells("a = typed", "b = agent again"))
    expect(await takeMessages()).toEqual([])
  })

  it("offers the text once when the save its merge scheduled fails too", async () => {
    const { hook, model } = await open()
    let writeCount = 0
    world.beforeWrite = () => {
      if (writeCount++ > 0) throw new Error("disk full")
      world.files.set(PATH, withCells("a = 1", "b = agent"))
    }
    model.edit(0, "a = typed")
    hook.unmount()
    await elapse(NOTEBOOK_SAVE_DELAY_MS * 2)
    expect(await takeMessages()).toEqual([{ title: UNSAVED, text: "a = typed" }])
  })

  it("shows no message for a merge or a failed save while the notebook is open, also in React's development remount", async () => {
    world.files.set(PATH, fileText(START))
    const hook = renderHook(() => useNotebookFile(PATH), { reactStrictMode: true })
    await settle()
    const model = new FakeNotebook(hook.result.current.initial as NotebookContent)
    act(() => hook.result.current.bindModel(model))
    model.edit(0, "a = typed")
    world.files.set(PATH, withCells("a = agent", "b = 1"))
    await elapse(NOTEBOOK_SAVE_DELAY_MS)
    expect(model.cells[0].source).toBe("a = agent")
    model.edit(1, "b = typed")
    world.failWrites = new Error("offline")
    await elapse(NOTEBOOK_SAVE_DELAY_MS)
    expect(hook.result.current.saveError).toBe("offline")
    expect(await takeMessages()).toEqual([])
  })
})

describe("follow", () => {
  it("ignores the echo of its own write and keeps what was typed since", async () => {
    const { hook, model } = await open()
    model.edit(0, "a = 2")
    await act(() => hook.result.current.save())
    model.edit(0, "a = typed after the save")
    await announce()
    expect(model.cells[0].source).toBe("a = typed after the save")
    expect(model.transactions).toEqual([])
  })

  it("ignores the echo that arrives while the write is still open", async () => {
    const held = Promise.withResolvers<void>()
    world.hold = () => held.promise
    const { hook, model } = await open()
    model.edit(0, "a = 2")
    const saving = hook.result.current.save()
    await settle()
    model.edit(0, "a = typed meanwhile")
    await announce()
    expect(model.cells[0].source).toBe("a = typed meanwhile")
    world.hold = null
    await act(async () => { held.resolve(); await saving })
    await announce()
    expect(model.cells[0].source).toBe("a = typed meanwhile")
    expect(model.transactions).toEqual([])
  })

  it("merges what someone else wrote into the model", async () => {
    const { model } = await open()
    model.edit(1, "b = typed")
    world.files.set(PATH, fileText(notebook(code("a", "a = agent"), code("b", "b = 1"), code("c", "c = agent", { outputs: [{ output_type: "stream", name: "stdout", text: "hi\n" }], execution_count: 1 }))))
    await announce()
    expect(model.cells.map((cell) => cell.source)).toEqual(["a = agent", "b = typed", "c = agent"])
    expect(model.cells[2].outputs).toEqual([{ output_type: "stream", name: "stdout", text: "hi\n" }])
    expect(model.cells[2].execution_count).toBe(1)
    expect(model.transactions.length).toBeGreaterThan(0)
    expect(model.transactions.every((undoable) => undoable === false)).toBe(true)
  })

  it("does not write the merged notebook back, only what the editor added to it", async () => {
    const { model } = await open()
    world.files.set(PATH, fileText(notebook(code("a", "a = agent"), code("b", "b = 1"))))
    await announce()
    await elapse(NOTEBOOK_SAVE_DELAY_MS * 2)
    expect(world.writes).toHaveLength(0)

    model.edit(1, "b = typed")
    await elapse(NOTEBOOK_SAVE_DELAY_MS)
    expect(world.writes).toHaveLength(1)
    expect(world.writes[0].text).toBe(fileText(notebook(code("a", "a = agent"), code("b", "b = typed"))))
  })

  it("merges a second change against the first", async () => {
    const { model } = await open()
    world.files.set(PATH, fileText(notebook(code("a", "a = agent"), code("b", "b = 1"))))
    await announce()
    model.edit(1, "b = typed")
    world.files.set(PATH, fileText(notebook(code("a", "a = agent again"), code("b", "b = 1"))))
    await announce()
    expect(model.cells.map((cell) => cell.source)).toEqual(["a = agent again", "b = typed"])
  })

  it("ignores a file that does not parse yet and takes the finished one", async () => {
    const { model } = await open()
    world.files.set(PATH, '{"cells": [')
    await announce()
    expect(model.transactions).toEqual([])
    world.files.set(PATH, fileText(notebook(code("a", "a = agent"), code("b", "b = 1"))))
    await announce()
    expect(model.cells[0].source).toBe("a = agent")
  })

  it("keeps the open notebook when a change cannot be read, and saves only over that change once it can", async () => {
    const { hook, model } = await open()
    model.edit(1, "b = typed")
    world.files.set(PATH, fileText(notebook(code("a", "a = agent"), code("b", "b = 1"))))
    world.failReads = new ApiError("refused", 403)
    await announce()
    await elapse(NOTEBOOK_SAVE_DELAY_MS)
    expect(hook.result.current.error).toBeNull()
    expect(hook.result.current.saveError).not.toBeNull()
    expect(world.writes).toHaveLength(0)

    world.failReads = null
    await act(() => hook.result.current.save())
    expect(hook.result.current.saveError).toBeNull()
    expect(world.files.get(PATH)).toBe(fileText(notebook(code("a", "a = agent"), code("b", "b = typed"))))
  })

  it("ignores a change of another file", async () => {
    const { model } = await open()
    world.files.set(PATH, fileText(notebook(code("a", "a = agent"), code("b", "b = 1"))))
    await announce("/work/other.ipynb")
    expect(model.cells[0].source).toBe("a = 1")
  })

  it("catches a model up with what changed before it was bound", async () => {
    world.files.set(PATH, fileText(START))
    const hook = renderHook(() => useNotebookFile(PATH))
    await settle()
    const shown = hook.result.current.initial as NotebookContent
    world.files.set(PATH, fileText(notebook(code("a", "a = agent"), code("b", "b = 1"))))
    await announce()
    const model = new FakeNotebook(shown)
    act(() => hook.result.current.bindModel(model))
    expect(model.cells[0].source).toBe("a = agent")
    await elapse(NOTEBOOK_SAVE_DELAY_MS * 2)
    expect(world.writes).toHaveLength(0)
  })
})

describe("rename", () => {
  const RENAMED = "/work/renamed.ipynb"

  it("moves reads, writes and following to the new path without a reload", async () => {
    const { hook, model } = await open()
    const readsBefore = world.reads.length
    world.files.set(RENAMED, world.files.get(PATH) as string)
    world.files.delete(PATH)
    const initial = hook.result.current.initial
    hook.rerender({ at: RENAMED })
    await settle()

    expect(world.reads).toHaveLength(readsBefore)
    expect(hook.result.current.initial).toBe(initial)

    model.edit(0, "a = after rename")
    await elapse(NOTEBOOK_SAVE_DELAY_MS)
    expect(world.writes.map((write) => write.path)).toEqual([RENAMED])
    expect(world.files.has(PATH)).toBe(false)
  })

  it("follows the new path and ignores the old one", async () => {
    const { hook, model } = await open()
    world.files.set(RENAMED, fileText(notebook(code("a", "a = agent"), code("b", "b = 1"))))
    hook.rerender({ at: RENAMED })
    await announce(PATH)
    expect(model.cells[0].source).toBe("a = 1")
    await announce(RENAMED)
    expect(model.cells[0].source).toBe("a = agent")
  })
})
