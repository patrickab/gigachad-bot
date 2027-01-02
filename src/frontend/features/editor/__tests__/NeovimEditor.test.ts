// The Neovim session's frames against a fake socket and terminal: opening, saving, renames, notebook keys, clipboard images.
import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ApiError, onFileChange } from "@/lib/client"
import { useNeovimTerminal, type NeovimDocument } from "../NeovimEditor"
import { FakeSocket, latestSocket } from "@/__tests__/fakeSocket"
import { FakeTerminal } from "./fakeXterm"

vi.mock("@xterm/xterm/css/xterm.css", () => ({}))
vi.mock("@xterm/xterm", async () => ({ Terminal: (await import("./fakeXterm")).FakeTerminal }))
vi.mock("@xterm/addon-fit", () => ({ FitAddon: class { fit() {}; proposeDimensions() { return undefined } } }))
vi.mock("@xterm/addon-webgl", () => ({ WebglAddon: class { onContextLoss() {}; dispose() {} } }))
vi.mock("@/lib/client/urls", () => ({ neovimSessionUrl: () => "ws://backend/neovim/session" }))
const api = vi.hoisted(() => ({
  storeWorkbenchImage: vi.fn<(path: string, image: Blob) => Promise<{ path: string; placeholder_path: string; reference: string; changed: string[] }>>(),
}))
vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))

/** Keeps the binary frames, the terminal's keys, apart from the JSON ones. */
class NeovimSocket extends FakeSocket {
  readonly binary: Uint8Array[] = []

  send(data: string | Uint8Array) {
    if (typeof data === "string") super.send(data)
    else this.binary.push(data)
  }

  get frames(): Record<string, unknown>[] { return super.frames as Record<string, unknown>[] }
}

const firstDocument: NeovimDocument = { key: "session", path: "/p/main.tex", filename: "main.tex", content: "text" }

interface FakeItem {
  kind: string
  type: string
  getAsFile: () => File | null
}

async function connect(options: Parameters<typeof useNeovimTerminal>[3] = {}, save = vi.fn<(text: string, path: string, base: string) => Promise<string>>(async (text) => text), document = firstDocument) {
  const view = renderHook(
    ({ document }: { document: NeovimDocument }) => useNeovimTerminal(document, save, vi.fn(), options),
    { initialProps: { document } },
  )
  await waitFor(() => expect(view.result.current.terminal).not.toBeNull(), { interval: 5 })
  return { ...view, socket: latestSocket() as NeovimSocket, save }
}

beforeEach(() => {
  api.storeWorkbenchImage.mockReset()
  FakeSocket.instances = []
  vi.stubGlobal("WebSocket", NeovimSocket)
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null)
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe("useNeovimTerminal frames", () => {
  it("keeps open_file and renamed sent while connecting for after the open frame, the others need an open socket", async () => {
    const { result, socket } = await connect()

    expect(result.current.send({ type: "open_file", path: "/p/chapter.tex" })).toBe(true)
    expect(result.current.send({ type: "renamed", from: "/p/main.tex", path: "/p/paper.tex" })).toBe(true)
    expect(result.current.send({ type: "insert_frame", text: "x" })).toBe(false)
    socket.open()

    expect(socket.frames.map((frame) => frame.type)).toEqual(["open", "open_file", "renamed"])
    expect(socket.frames[0]).toMatchObject({ path: "/p/main.tex", filename: "main.tex", content: "text" })
    expect(socket.frames[2]).toEqual({ type: "renamed", from: "/p/main.tex", path: "/p/paper.tex" })
  })

  it("sends the latest text of each path pushed while the session opens once it is open, then sends at once", async () => {
    const { result, socket } = await connect()

    expect(result.current.send({ type: "set_content", content: "first", path: "/p/main.tex" })).toBe(true)
    expect(result.current.send({ type: "set_content", content: "second", path: "/p/main.tex" })).toBe(true)
    expect(result.current.send({ type: "set_content", content: "chapter", path: "/p/chapter.tex" })).toBe(true)
    expect(socket.frames).toEqual([])
    socket.open()
    expect(result.current.send({ type: "set_content", content: "third", path: "/p/main.tex" })).toBe(true)

    expect(socket.frames.slice(1)).toEqual([
      { type: "set_content", content: "second", path: "/p/main.tex" },
      { type: "set_content", content: "chapter", path: "/p/chapter.tex" },
      { type: "set_content", content: "third", path: "/p/main.tex" },
    ])
  })

  it("takes no text without a session", () => {
    const { result } = renderHook(() => useNeovimTerminal(null, vi.fn(), vi.fn()))

    expect(result.current.send({ type: "set_content", content: "text", path: "/p/main.tex" })).toBe(false)
  })

  it("renames the buffer of the previous path when the path of the document changes under the same key", async () => {
    const { rerender, socket } = await connect()
    socket.open()

    rerender({ document: { ...firstDocument, path: "/p/other.tex", filename: "other.tex" } })

    expect(socket.frames.at(-1)).toEqual({ type: "renamed", from: "/p/main.tex", path: "/p/other.tex" })
  })

  it("sends the line and column open_file is given", async () => {
    const { result, socket } = await connect()
    socket.open()

    expect(result.current.send({ type: "open_file", path: "/p/main.tex", line: 42, column: 17 })).toBe(true)

    expect(socket.frames.at(-1)).toEqual({ type: "open_file", path: "/p/main.tex", line: 42, column: 17 })
  })

  it("saves with the content, path and base the save frame names", async () => {
    const { save, socket } = await connect()
    socket.open()

    socket.receive({ type: "save", id: 7, path: "/p/chapter.tex", content: "body", base: "stored body" })

    await waitFor(() => expect(socket.frames.at(-1)).toEqual({ type: "saved", id: 7, content: "body" }))
    expect(save).toHaveBeenCalledWith("body", "/p/chapter.tex", "stored body")
  })

  it("writes a file that is gone anew with a second :w, never with a save of the app", async () => {
    const { save, socket, result } = await connect()
    save.mockImplementation(async (text: string, _path: string, base: string) => {
      if (base !== "") throw new ApiError("gone", 409, "file_gone")
      return text
    })
    socket.open()
    const write = (id: number) => socket.receive({ type: "save", id, path: "/p/main.tex", content: "body", base: "stored" })

    const writeForApp = async (id: number) => {
      const saved = result.current.saveUnsaved("/p/main.tex")
      write(id)
      await waitFor(() => expect(socket.frames.at(-1)).toEqual({ type: "saved", id, error: expect.stringContaining("type :w twice") }))
      socket.receive({ type: "written", path: "/p/main.tex", error: "gone" })
      await expect(saved).rejects.toThrow("gone")
    }

    await writeForApp(1)
    await writeForApp(2)
    write(3)
    await waitFor(() => expect(socket.frames.at(-1)).toEqual({ type: "saved", id: 3, error: expect.stringContaining("Save again") }))
    await writeForApp(4)
    write(5)
    await waitFor(() => expect(socket.frames.at(-1)).toEqual({ type: "saved", id: 5, content: "body" }))
  })

  it("copies a yank also without navigator.clipboard", async () => {
    document.execCommand = vi.fn(() => true)
    const { socket } = await connect()
    socket.open()

    socket.receive({ type: "yank", content: "line" })

    expect(document.execCommand).toHaveBeenCalledWith("copy")
    Reflect.deleteProperty(document, "execCommand")
  })

  it("follows the unsaved text of a buffer, and saves it on request with Neovim's reason when it cannot", async () => {
    const { socket, result } = await connect()
    socket.open()
    act(() => socket.receive({ type: "unsaved", path: "/p/a.md", content: "typed" }))
    expect(result.current.unsaved.get("/p/a.md")).toBe("typed")
    const refused = result.current.saveUnsaved("/p/a.md")
    expect(JSON.parse(socket.sent.at(-1)!)).toEqual({ type: "write", path: "/p/a.md" })
    socket.receive({ type: "written", path: "/p/a.md", error: "stale" })
    await expect(refused).rejects.toThrow("stale")
    const saved = result.current.saveUnsaved("/p/a.md")
    socket.receive({ type: "written", path: "/p/a.md", error: null })
    await saved
    act(() => socket.receive({ type: "unsaved", path: "/p/a.md", content: null }))
    expect(result.current.unsaved.size).toBe(0)
  })

  it("hands forward_search frames to the forward_search handler", async () => {
    const onForwardSearch = vi.fn()
    const { socket } = await connect({ on: { forward_search: onForwardSearch } })
    socket.open()

    socket.receive({ type: "forward_search", path: "/p/chapter.tex", line: 12 })

    expect(onForwardSearch).toHaveBeenCalledExactlyOnceWith({ type: "forward_search", path: "/p/chapter.tex", line: 12 })
  })
})

describe("useNeovimTerminal notebook", () => {
  const notebookDocument: NeovimDocument = { key: "nb", path: "/p/a.ipynb.py", filename: "a.ipynb.py", content: "# %%\nx = 1\n", notebook: true }

  it("opens a notebook session as one and hands its run_cell frames to the run_cell handler", async () => {
    const onRunCell = vi.fn()
    const { socket } = await connect({ on: { run_cell: onRunCell } }, undefined, notebookDocument)
    socket.open()

    expect(socket.frames[0]).toMatchObject({ type: "open", path: "/p/a.ipynb.py", content: "# %%\nx = 1\n", notebook: true })
    socket.receive({ type: "run_cell", path: "/p/a.ipynb.py", line: 2 })
    expect(onRunCell).toHaveBeenCalledWith({ type: "run_cell", path: "/p/a.ipynb.py", line: 2 })
  })

  it("sends Shift+Enter and Ctrl+Enter as their CSI-u keys for a notebook only and leaves other keys to xterm", async () => {
    const cell = await connect({}, undefined, notebookDocument)
    const sendKey = (init: KeyboardEventInit, type = "keydown") => {
      const event = new KeyboardEvent(type, { cancelable: true, ...init })
      return { event, handled: FakeTerminal.keyHandler?.(event) }
    }

    cell.socket.open()
    expect(sendKey({ key: "Enter", shiftKey: true })).toMatchObject({ handled: false })
    expect(sendKey({ key: "Enter", shiftKey: true }, "keypress")).toMatchObject({ handled: false })
    expect(sendKey({ key: "Enter", ctrlKey: true })).toMatchObject({ handled: false })
    expect(sendKey({ key: "Enter" }).handled).toBe(true)
    expect(sendKey({ key: "Enter", shiftKey: true, ctrlKey: true }).handled).toBe(true)
    expect(sendKey({ key: "Enter", ctrlKey: true, altKey: true }).handled).toBe(true)
    expect(sendKey({ key: "a", shiftKey: true }).handled).toBe(true)
    expect(cell.socket.binary.map((data) => new TextDecoder().decode(data))).toEqual(["\x1b[13;2u", "\x1b[13;5u"])

    cell.unmount()
    const plain = await connect()
    plain.socket.open()
    expect(sendKey({ key: "Enter", shiftKey: true }).handled).toBe(true)
    expect(sendKey({ key: "Enter", ctrlKey: true }).handled).toBe(true)
    expect(plain.socket.binary).toEqual([])
  })
})

describe("clipboard paste", () => {
  const screenshot = new File(["png"], "shot.png", { type: "image/png" })
  const reference = "\\includegraphics[width=\\linewidth]{imgs/img-20260101-120000.png}"
  const stored = { path: "/p/imgs/img-20260101-120000.png", placeholder_path: "imgs/img-20260101-120000.png", reference, changed: ["/p/main.tex"] }
  const item = (kind: string, type: string, file: File | null = null) => ({ kind, type, getAsFile: () => file })
  const clipboardItem = (parts: Record<string, Blob>) => ({ types: Object.keys(parts), getType: async (type: string) => parts[type] })

  /** Open the session, answer `clipboard.read()` with *items* (or *denied*) and ask for a paste at *path*. */
  async function readRequest(path: string, items: ReturnType<typeof clipboardItem>[], denied = false) {
    const read = vi.fn(async () => { if (denied) throw new DOMException("denied", "NotAllowedError"); return items })
    vi.stubGlobal("navigator", { clipboard: { read } })
    const { socket } = await connect()
    socket.open()
    socket.receive({ type: "clipboard_read", id: 3, path })
    await waitFor(() => expect(socket.frames.at(-1)).toMatchObject({ type: "clipboard", id: 3 }), { interval: 5 })
    return socket
  }

  it("stores a PNG of the clipboard and answers its reference with a newline", async () => {
    api.storeWorkbenchImage.mockResolvedValueOnce(stored)
    const heard = vi.fn()
    const stop = onFileChange(() => true, heard)
    const socket = await readRequest("/p/main.tex", [clipboardItem({ "image/png": screenshot })])

    expect(api.storeWorkbenchImage).toHaveBeenCalledExactlyOnceWith("/p/main.tex", screenshot)
    expect(socket.frames.at(-1)).toEqual({ type: "clipboard", id: 3, text: `${reference}\n` })
    expect(heard.mock.calls).toEqual([["/p/imgs/img-20260101-120000.png"], ["/p/main.tex"]])
    stop()
  })

  it("answers the text of the clipboard, also when a picture comes with it", async () => {
    const text = Object.assign(new Blob(["a\tb"]), { text: async () => "a\tb" })
    const socket = await readRequest("/p/main.tex", [clipboardItem({ "text/plain": text, "image/png": screenshot })])

    expect(socket.frames.at(-1)).toEqual({ type: "clipboard", id: 3, text: "a\tb" })
    expect(api.storeWorkbenchImage).not.toHaveBeenCalled()
  })

  it("answers an error when the clipboard permission is denied", async () => {
    const socket = await readRequest("/p/main.tex", [], true)

    expect(socket.frames.at(-1)).toEqual({ type: "clipboard", id: 3, error: expect.any(String) })
  })

  it.each(["/p/notes.txt", "project/notes.md"])("answers an error for an image into %s without uploading", async (path) => {
    const socket = await readRequest(path, [clipboardItem({ "image/png": screenshot })])

    expect(socket.frames.at(-1)).toEqual({ type: "clipboard", id: 3, error: expect.any(String) })
    expect(api.storeWorkbenchImage).not.toHaveBeenCalled()
  })

  it("answers the reason when the image cannot be stored", async () => {
    api.storeWorkbenchImage.mockRejectedValueOnce(new Error("Image is too large"))
    const socket = await readRequest("/p/main.tex", [clipboardItem({ "image/png": screenshot })])

    expect(socket.frames.at(-1)).toEqual({ type: "clipboard", id: 3, error: "Image is too large" })
  })

  describe("paste event", () => {
    /** Mount the terminal and paste *items* into its host element. */
    async function paste(items: FakeItem[], options: Parameters<typeof useNeovimTerminal>[3] = {}) {
      const { result, socket } = await connect(options)
      socket.open()
      const parent = window.document.createElement("div")
      result.current.terminal?.attach(parent)
      const event = new Event("paste", { bubbles: true, cancelable: true })
      Object.assign(event, { clipboardData: { items } })
      parent.firstElementChild?.dispatchEvent(event)
      return { event, socket }
    }

    it("stores a pasted PNG and sends it as an image for the cursor line", async () => {
      api.storeWorkbenchImage.mockResolvedValueOnce(stored)
      const { event, socket } = await paste([item("file", "image/png", screenshot)])

      expect(event.defaultPrevented).toBe(true)
      await waitFor(() => expect(socket.frames.at(-1)).toEqual({ type: "insert_image", path: "imgs/img-20260101-120000.png", reference }))
      expect(api.storeWorkbenchImage).toHaveBeenCalledExactlyOnceWith("/p/main.tex", screenshot)
    })

    it("stores a pasted PNG next to the buffer on screen", async () => {
      api.storeWorkbenchImage.mockResolvedValueOnce(stored)
      await paste([item("file", "image/png", screenshot)], { shownPath: () => "/p/chapter.tex" })

      await waitFor(() => expect(api.storeWorkbenchImage).toHaveBeenCalledExactlyOnceWith("/p/chapter.tex", screenshot))
    })

    it("sends a message when the image is too large", async () => {
      api.storeWorkbenchImage.mockRejectedValueOnce(new Error("Image is too large"))
      const { socket } = await paste([item("file", "image/png", screenshot)])

      await waitFor(() => expect(socket.frames.at(-1)).toEqual({ type: "message", text: "Image is too large" }))
      expect(socket.frames.map((frame) => frame.type)).not.toContain("insert_image")
    })

    it.each([
      ["a PNG that comes with text", [item("string", "text/plain"), item("file", "image/png", screenshot)]],
      ["a JPEG", [item("file", "image/jpeg", new File(["jpg"], "shot.jpg", { type: "image/jpeg" }))]],
    ])("leaves %s to the terminal", async (_name, items) => {
      const { event } = await paste(items)

      expect(event.defaultPrevented).toBe(false)
      expect(api.storeWorkbenchImage).not.toHaveBeenCalled()
    })
  })
})
