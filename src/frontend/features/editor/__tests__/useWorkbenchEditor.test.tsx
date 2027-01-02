// The editor's Neovim session over several files: renames, saves, outside changes and what waits for the session to start.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import type { NeovimDocument, NeovimStatus } from "@/features/editor/NeovimEditor"
import type { NeovimCommand, NeovimEventHandlers } from "@/features/editor/neovimProtocol"
import { announceFileMove, announceFileRemoval, type ChangeEvent } from "@/lib/client"
import { FakeSocket, latestSocket, stubFakeSocket } from "@/__tests__/fakeSocket"

const api = vi.hoisted(() => ({
  loadFileViewerText: vi.fn<(path: string) => Promise<string>>(),
  writeRootFile: vi.fn<(path: string, text: string, base: string) => Promise<string | undefined>>(async () => undefined),
}))
vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
const feed = vi.hoisted(() => {
  const listeners = new Set<(event: ChangeEvent) => void>()
  return { listeners, send: (event: ChangeEvent) => listeners.forEach((listener) => listener(event)) }
})
vi.mock("@/lib/client/streams/changes", () => ({
  syncCursorReady: () => Promise.resolve(),
  subscribeToChanges: (listener: (event: ChangeEvent) => void) => {
    feed.listeners.add(listener)
    return () => { feed.listeners.delete(listener) }
  },
}))
const follow = vi.hoisted(() => ({ files: [] as readonly string[], changed: null as ((path: string) => void) | null }))
vi.mock("@/hooks/useFollowFiles", () => ({
  useFollowFiles: (files: readonly string[], onChange: (path: string) => void) => {
    follow.files = files
    follow.changed = onChange
  },
}))

vi.mock("@xterm/xterm/css/xterm.css", () => ({}))
vi.mock("@xterm/xterm", async () => ({ Terminal: (await import("./fakeXterm")).FakeTerminal }))
vi.mock("@xterm/addon-fit", () => ({ FitAddon: class {} }))
vi.mock("@xterm/addon-webgl", () => ({ WebglAddon: class {} }))

/** What the hook handed `useNeovimTerminal` on its latest render. */
interface Session {
  document: NeovimDocument | null
  save: (text: string, path: string, base: string) => Promise<string>
  quit: (restart: () => void) => void
  events: NeovimEventHandlers
}
const editor = vi.hoisted(() => ({
  /** Runs the real session over `FakeSocket` instead of the fakes in `ops`. */
  isReal: false,
  session: null as Session | null,
  status: { state: "running" } as NeovimStatus,
  ops: {
    restart: vi.fn(),
    saveUnsaved: vi.fn(async (_path: string) => {}),
    setContent: vi.fn<(text: string, path?: string) => boolean>(() => true),
    openFile: vi.fn<(path: string, line?: number, column?: number) => boolean>(() => true),
    renameFile: vi.fn<(from: string, to: string) => boolean>(() => true),
  },
}))
vi.mock("@/features/editor/NeovimEditor", async (importActual) => {
  const { useNeovimTerminal } = await importActual<typeof import("@/features/editor/NeovimEditor")>()
  const useFakeNeovimTerminal: typeof useNeovimTerminal = (document, save, quit, options) => {
    editor.session = { document, save, quit, events: options?.on ?? {} }
    const { ops } = editor
    const send = (command: NeovimCommand) => {
      switch (command.type) {
        case "set_content": return ops.setContent(command.content, command.path)
        case "open_file": return command.line === undefined ? ops.openFile(command.path) : ops.openFile(command.path, command.line, command.column)
        case "renamed": return ops.renameFile(command.from, command.path)
        default: return false
      }
    }
    return { unsaved: new Map(), saveUnsaved: ops.saveUnsaved, terminal: null, status: editor.status, restart: ops.restart, send }
  }
  return { NeovimEditor: () => null, useNeovimTerminal: (...args: Parameters<typeof useNeovimTerminal>) => (editor.isReal ? useNeovimTerminal : useFakeNeovimTerminal)(...args) }
})
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: true, enabled: true, setPreferred: () => {} }) }))

import { useWorkbenchEditor } from "../useWorkbenchEditor"
import { FilePanelProvider, FilePanelSlot, useOpenFile } from "../FilePanel"

/** The socket of the `count`th session, once it connects. */
const socketOf = (count: number) => waitFor(() => {
  expect(FakeSocket.instances).toHaveLength(count)
  return latestSocket()
})

/** Accept `socket` and wait until Neovim is started over it, which also takes the terminal and the text. */
async function startSession(socket: FakeSocket) {
  act(() => socket.open())
  await waitFor(() => expect(socket.frames).not.toEqual([]))
}

const MAIN = "/home/me/thesis/main.tex"
const CHAPTER = "/home/me/thesis/chapters/intro.tex"
const RENAMED = "/home/me/thesis/chapters/opening.tex"
const textOf = (path: string) => `text of ${path}`
const moved = (from: string, to: string): ChangeEvent => ({ seq: 1, resource_kind: "document", resource_key: from, moved_to: to, version: null, operation: "move", device_id: "other" })

const callbacks = () => ({ onPathChange: vi.fn(), onSaved: vi.fn(), onClose: vi.fn(), onSelection: vi.fn(), onNotice: vi.fn() })

/** The editor over `MAIN`, loaded. `rerender({ path })` is the tab's item changing its path. */
async function openEditor(enabled = true) {
  api.loadFileViewerText.mockImplementation(async (path) => textOf(path))
  const props = callbacks()
  const view = renderHook(({ path }) => useWorkbenchEditor({ path, enabled, ...props }), { initialProps: { path: MAIN } })
  await waitFor(() => expect(view.result.current.content).not.toBeNull())
  const session = () => {
    if (!editor.session) throw new Error("No Neovim session")
    return editor.session
  }
  return { ...view, props, session, synced: () => view.result.current.synced.current }
}

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.clearAllMocks()
  editor.session = null
  editor.status = { state: "running" }
})

describe("useWorkbenchEditor", () => {
  it("renames the buffer of a file this device or another one renamed, once, and follows it with the shown path", async () => {
    const { rerender, synced } = await openEditor()
    rerender({ path: CHAPTER })
    await waitFor(() => expect(editor.ops.openFile).toHaveBeenCalledTimes(1))

    act(() => announceFileMove({ from: CHAPTER, to: RENAMED }))
    expect(editor.ops.renameFile).toHaveBeenCalledExactlyOnceWith(CHAPTER, RENAMED)
    expect(synced().has(CHAPTER)).toBe(false)
    expect(synced().get(RENAMED)).toBe(textOf(CHAPTER))

    // The change feed echoes the rename and the tab's item takes the new path: neither renames or opens anything
    act(() => feed.send(moved(CHAPTER, RENAMED)))
    rerender({ path: RENAMED })
    expect(editor.ops.renameFile).toHaveBeenCalledTimes(1)
    expect(editor.ops.openFile).toHaveBeenCalledTimes(1)

    // Another device's rename renames an open file too, and a file that is not open nothing
    act(() => feed.send(moved("/home/me/thesis/other.tex", "/home/me/thesis/elsewhere.tex")))
    expect(editor.ops.renameFile).toHaveBeenCalledTimes(1)
    act(() => feed.send(moved(MAIN, "/home/me/thesis/thesis.tex")))
    expect(editor.ops.renameFile).toHaveBeenLastCalledWith(MAIN, "/home/me/thesis/thesis.tex")
    expect(synced().get("/home/me/thesis/thesis.tex")).toBe(textOf(MAIN))
  })

  it("saves every file opened in the session, and says when one could not be", async () => {
    const { result, rerender, synced } = await openEditor()
    rerender({ path: CHAPTER })
    await waitFor(() => expect(synced().has(CHAPTER)).toBe(true))
    await result.current.saveAll()
    expect(editor.ops.saveUnsaved.mock.calls.map(([path]) => path).sort()).toEqual([CHAPTER, MAIN].sort())

    editor.ops.saveUnsaved.mockImplementation(async (path) => { if (path === MAIN) throw new Error("disk full") })
    await expect(result.current.saveAll()).rejects.toThrow("disk full")
    editor.ops.saveUnsaved.mockImplementation(async () => {})
  })

  it.each([
    { edits: "no unsaved edits", refusal: null },
    { edits: "unsaved edits", refusal: "The file was deleted or moved on disk, so nothing was saved." },
  ])("saves the panel's files when the shown one is deleted, and closes unless a save is refused: $edits", async ({ refusal }) => {
    function OpenButtons() {
      const openFile = useOpenFile()
      return <>{[MAIN, CHAPTER].map((path) => <button key={path} onClick={() => openFile(path)}>open {path}</button>)}</>
    }
    render(<FilePanelProvider><OpenButtons /><FilePanelSlot /></FilePanelProvider>)
    fireEvent.click(screen.getByRole("button", { name: `open ${MAIN}` }))
    await waitFor(() => expect(follow.files).toEqual([MAIN]))
    fireEvent.click(screen.getByRole("button", { name: `open ${CHAPTER}` }))
    await waitFor(() => expect(follow.files).toEqual([MAIN, CHAPTER]))

    editor.ops.saveUnsaved.mockImplementation(async (path) => { if (refusal !== null && path === CHAPTER) throw new Error(refusal) })
    await act(async () => announceFileRemoval(CHAPTER))
    expect(editor.ops.saveUnsaved.mock.calls.map(([path]) => path).sort()).toEqual([CHAPTER, MAIN].sort())
    if (refusal === null) expect(screen.queryByRole("region")).toBeNull()
    else expect(screen.getByRole("region")).toHaveTextContent(refusal)
    editor.ops.saveUnsaved.mockImplementation(async () => {})
  })

  it("pushes an outside change of an open file into Neovim, unless it matches the synced text", async () => {
    const { synced } = await openEditor()
    expect(follow.files).toEqual([MAIN])

    await act(async () => follow.changed?.(MAIN))
    expect(editor.ops.setContent).not.toHaveBeenCalled()

    api.loadFileViewerText.mockResolvedValueOnce("agent edit")
    await act(async () => follow.changed?.(MAIN))
    expect(editor.ops.setContent).toHaveBeenCalledExactlyOnceWith("agent edit", MAIN)
    expect(synced().get(MAIN)).toBe("agent edit")
  })

  it("shows an outside change while the session is stopped, and a restart opens with it", async () => {
    const { result, session } = await openEditor()
    editor.ops.setContent.mockReturnValueOnce(false)

    api.loadFileViewerText.mockResolvedValueOnce("agent edit")
    await act(async () => follow.changed?.(MAIN))
    expect(result.current.synced.current.get(MAIN)).toBe("agent edit")

    act(() => result.current.restart())
    expect(session().document?.content).toBe("agent edit")
  })

  it("starts a fresh session after `:q`, which shows the file in front again", async () => {
    const { rerender, props, session } = await openEditor()
    rerender({ path: CHAPTER })
    await waitFor(() => expect(editor.ops.openFile).toHaveBeenCalledTimes(1))
    act(() => session().quit(editor.ops.restart))
    expect(props.onClose).toHaveBeenCalledOnce()
    expect(editor.ops.restart).toHaveBeenCalledOnce()
    await waitFor(() => expect(editor.ops.openFile).toHaveBeenCalledTimes(2))
    expect(editor.ops.openFile).toHaveBeenLastCalledWith(CHAPTER)
  })

  it("reads a shown file no further while the session is stopped, and once after a restart", async () => {
    const { result, rerender } = await openEditor()
    vi.useFakeTimers()
    editor.status = { state: "stopped", message: "Neovim stopped" }
    editor.ops.openFile.mockReturnValue(false)
    api.loadFileViewerText.mockClear()

    rerender({ path: CHAPTER })
    await act(() => vi.advanceTimersByTimeAsync(2000))
    expect(api.loadFileViewerText).not.toHaveBeenCalled()

    editor.status = { state: "running" }
    editor.ops.openFile.mockReturnValue(true)
    act(() => result.current.restart())
    await act(() => vi.advanceTimersByTimeAsync(2000))
    expect(api.loadFileViewerText).toHaveBeenCalledExactlyOnceWith(CHAPTER)
    expect(result.current.synced.current.get(CHAPTER)).toBe(textOf(CHAPTER))
  })

  it("keeps a file open in Neovim, whose text may be unsaved, when a jump to its line fails", async () => {
    const { result, session, props } = await openEditor()
    act(() => session().events.open_failed?.({ type: "open_failed", path: MAIN, message: "Neovim did not answer" }))
    expect(props.onNotice).toHaveBeenLastCalledWith("Neovim did not answer")
    expect(session().document).not.toBeNull()
    await result.current.saveAll()
    expect(editor.ops.saveUnsaved.mock.calls.map(([path]) => path)).toEqual([MAIN])
  })

  describe("while the session is starting", () => {
    beforeEach(() => {
      editor.isReal = true
      stubFakeSocket()
      vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null)
    })
    afterEach(() => {
      cleanup()
      editor.isReal = false
      vi.unstubAllGlobals()
    })

    /** An editor whose session connects, after a line of `MAIN` and then `CHAPTER` were asked for. */
    async function openWhileStarting() {
      const view = await openEditor()
      act(() => view.result.current.reveal(MAIN, 3))
      view.rerender({ path: CHAPTER })
      await waitFor(() => expect(view.synced().has(CHAPTER)).toBe(true))
      return view
    }

    it("opens files and takes renames once the session is ready, once and in order", async () => {
      const { rerender } = await openWhileStarting()
      act(() => announceFileMove({ from: CHAPTER, to: RENAMED }))
      rerender({ path: RENAMED })
      const socket = await socketOf(1)
      expect(socket.frames).toEqual([])

      await startSession(socket)
      expect(socket.frames[0]).toMatchObject({ type: "open", path: MAIN, content: textOf(MAIN) })
      expect(socket.frames.slice(1)).toEqual([
        { type: "open_file", path: MAIN, line: 3, column: 0 },
        { type: "open_file", path: CHAPTER },
        { type: "renamed", from: CHAPTER, path: RENAMED },
      ])
    })

    it("shows a line asked for before the first file is read", async () => {
      const reading = Promise.withResolvers<string>()
      api.loadFileViewerText.mockReturnValue(reading.promise)
      const { result } = renderHook(() => useWorkbenchEditor({ path: MAIN, enabled: true, ...callbacks() }))
      act(() => result.current.reveal(MAIN, 7))
      await act(async () => reading.resolve("text"))

      const socket = await socketOf(1)
      await startSession(socket)
      expect(socket.frames.slice(1)).toEqual([{ type: "open_file", path: MAIN, line: 7, column: 0 }])
    })

    /** An editor whose session is connected while the text of `MAIN` is still being read. */
    async function openWhileReading() {
      const reading = Promise.withResolvers<string>()
      api.loadFileViewerText.mockImplementation(async (path) => path === MAIN ? reading.promise : textOf(path))
      const view = renderHook(({ path }) => useWorkbenchEditor({ path, enabled: true, ...callbacks() }), { initialProps: { path: MAIN } })
      const socket = await socketOf(1)
      act(() => socket.open())
      await waitFor(() => expect(view.result.current.terminal).not.toBeNull())
      return { ...view, socket, reading }
    }

    it("starts Neovim with a file's text only once that is read", async () => {
      const { socket, reading } = await openWhileReading()
      expect(socket.frames).toEqual([])
      await act(async () => reading.resolve("text"))
      expect(socket.frames).toMatchObject([{ type: "open", path: MAIN, content: "text" }])
    })

    it("starts no Neovim for a file that cannot be read", async () => {
      const { result, socket, reading } = await openWhileReading()
      await act(async () => reading.reject(new Error("gone")))
      expect(result.current.loadError).not.toBeNull()
      expect(socket.isClosedByClient).toBe(true)
      expect(socket.frames).toEqual([])
      expect(FakeSocket.instances).toHaveLength(1)
    })

    it("starts no Neovim for a file closed while it is read", async () => {
      const { unmount, socket, reading } = await openWhileReading()
      unmount()
      await act(async () => reading.resolve("text"))
      expect(socket.isClosedByClient).toBe(true)
      expect(socket.frames).toEqual([])
    })

    it("shows the file that replaced one still being read, each with its own text", async () => {
      const { rerender, result, socket, reading } = await openWhileReading()
      rerender({ path: CHAPTER })
      await act(async () => reading.resolve("text"))
      await waitFor(() => expect(socket.frames).toHaveLength(2))
      expect(socket.frames).toMatchObject([{ type: "open", path: MAIN, content: "text" }, { type: "open_file", path: CHAPTER }])
      expect([...result.current.synced.current]).toEqual([[MAIN, "text"], [CHAPTER, textOf(CHAPTER)]])
    })

    it("sends nothing that waited for a closed session to the next one", async () => {
      const { result } = await openWhileStarting()
      const closed = await socketOf(1)
      act(() => result.current.restart())
      const next = await socketOf(2)

      await startSession(next)
      // The file in front, without the line asked for before
      expect(next.frames).toMatchObject([{ type: "open", path: MAIN }, { type: "open_file", path: CHAPTER }])
      expect(closed.frames).toEqual([])
    })
  })

  it("saves each file under the path Neovim names, one write at a time", async () => {
    const { session, synced, props } = await openEditor()
    const slow = Promise.withResolvers<undefined>()
    api.writeRootFile.mockReturnValueOnce(slow.promise)

    let first: Promise<string> = Promise.resolve("")
    let second: Promise<string> = Promise.resolve("")
    act(() => {
      first = session().save("one", MAIN, textOf(MAIN))
      second = session().save("two", MAIN, "one")
    })
    await waitFor(() => expect(api.writeRootFile).toHaveBeenCalledTimes(1))
    await act(async () => {
      slow.resolve(undefined)
      await Promise.all([first, second])
    })
    expect(api.writeRootFile.mock.calls).toEqual([[MAIN, "one", textOf(MAIN)], [MAIN, "two", "one"]])
    expect(synced().get(MAIN)).toBe("two")
    expect(props.onSaved).toHaveBeenLastCalledWith("two", MAIN)

    await act(() => session().save("hidden edit", CHAPTER, textOf(CHAPTER)))
    expect(api.writeRootFile).toHaveBeenLastCalledWith(CHAPTER, "hidden edit", textOf(CHAPTER))
    expect(props.onSaved).toHaveBeenLastCalledWith("hidden edit", CHAPTER)
    expect(synced().has(CHAPTER)).toBe(false)
  })

  it("reads a changed file only after the save under way, so Neovim never gets text that save replaced", async () => {
    const { session, synced } = await openEditor()
    let onDisk = "agent edit"
    api.loadFileViewerText.mockImplementation(async () => onDisk)
    const writing = Promise.withResolvers<void>()
    api.writeRootFile.mockImplementationOnce(async () => {
      await writing.promise
      onDisk = "agent edit and mine"
      return onDisk
    })

    const saved = session().save("mine", MAIN, textOf(MAIN))
    await act(async () => follow.changed?.(MAIN))
    await act(async () => {
      writing.resolve()
      await saved
    })
    expect(editor.ops.setContent).not.toHaveBeenCalled()
    expect(synced().get(MAIN)).toBe("agent edit and mine")
  })

  it("takes the merged text a write answers, and keeps the file's text when the write is refused", async () => {
    const { session, synced, props } = await openEditor()

    api.writeRootFile.mockResolvedValueOnce("theirs and mine")
    await act(async () => expect(await session().save("mine", MAIN, "older")).toBe("theirs and mine"))
    expect(api.writeRootFile).toHaveBeenLastCalledWith(MAIN, "mine", "older")
    expect(synced().get(MAIN)).toBe("theirs and mine")
    expect(props.onSaved).toHaveBeenLastCalledWith("theirs and mine", MAIN)

    api.writeRootFile.mockRejectedValueOnce(new Error("The file changed on disk"))
    await act(async () => expect(session().save("conflict", MAIN, "older")).rejects.toThrow("changed on disk"))
    expect(synced().get(MAIN)).toBe("theirs and mine")
    expect(props.onSaved).toHaveBeenCalledTimes(1)
  })
})
