import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import type { NeovimDocument, NeovimStatus } from "@/features/editor/NeovimEditor"
import type { NeovimCommand } from "@/features/editor/neovimProtocol"
import { announceFileMove, type ChangeEvent } from "@/lib/client"

const api = vi.hoisted(() => ({
  ApiError: class ApiError extends Error { status = 500 },
  loadFileViewerText: vi.fn<(path: string) => Promise<string>>(),
  writeRootFile: vi.fn<(path: string, text: string, base: string) => Promise<string | undefined>>(async () => undefined),
}))
vi.mock("@/lib/client/api", () => api)
const feed = vi.hoisted(() => ({ listener: null as ((event: ChangeEvent) => void) | null }))
vi.mock("@/lib/client/streams/changes", () => ({
  syncCursorReady: () => Promise.resolve(),
  subscribeToChanges: (listener: (event: ChangeEvent) => void) => {
    feed.listener = listener
    return () => { feed.listener = null }
  },
}))
const follow = vi.hoisted(() => ({ files: [] as readonly string[], changed: null as ((path: string) => void) | null }))
vi.mock("@/hooks/useFollowFiles", () => ({
  useFollowFiles: (files: readonly string[], onChange: (path: string) => void) => {
    follow.files = files
    follow.changed = onChange
  },
}))

/** What the hook handed `useNeovimTerminal` on its latest render. */
interface Session {
  document: NeovimDocument | null
  save: (text: string, path: string, base: string) => Promise<string>
  quit: (restart: () => void) => void
}
const editor = vi.hoisted(() => ({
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
vi.mock("@/features/editor/NeovimEditor", () => ({
  useNeovimTerminal: (document: Session["document"], save: Session["save"], quit: Session["quit"]) => {
    editor.session = { document, save, quit }
    // Each command goes to its own fake, so a test names the command it expects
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
  },
}))

import { useWorkbenchEditor } from "../useWorkbenchEditor"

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
    act(() => feed.listener?.(moved(CHAPTER, RENAMED)))
    rerender({ path: RENAMED })
    expect(editor.ops.renameFile).toHaveBeenCalledTimes(1)
    expect(editor.ops.openFile).toHaveBeenCalledTimes(1)

    // Another device's rename renames an open file too, and a file that is not open nothing
    act(() => feed.listener?.(moved("/home/me/thesis/other.tex", "/home/me/thesis/elsewhere.tex")))
    expect(editor.ops.renameFile).toHaveBeenCalledTimes(1)
    act(() => feed.listener?.(moved(MAIN, "/home/me/thesis/thesis.tex")))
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
    expect(result.current.shownText).toBe("agent edit")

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

    // The restarted session takes a few tries to open
    editor.status = { state: "running" }
    act(() => result.current.restart())
    await act(() => vi.advanceTimersByTimeAsync(2000))
    editor.ops.openFile.mockReturnValue(true)
    await act(() => vi.advanceTimersByTimeAsync(2000))
    expect(api.loadFileViewerText).toHaveBeenCalledExactlyOnceWith(CHAPTER)
    expect(result.current.shownText).toBe(textOf(CHAPTER))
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
