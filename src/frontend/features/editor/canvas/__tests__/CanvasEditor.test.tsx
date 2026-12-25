/**
 * Canvas editor regression tests: undo/redo history.
 *
 * History used to be a stroke-only stack: deleting a frame, moving anything or
 * erasing was unrecoverable, and Ctrl+Z after one of those silently ate an
 * unrelated stroke. It now records only entities touched by a local gesture, so
 * undo/redo leave remote additions and later remote changes alone.
 *
 * The pre-change document must be captured when the mutation is dispatched, NOT
 * inside the setState updater — those run during the next render, after liveRef
 * already points at the post-change document, which would make undo a no-op.
 */
import { useState } from "react"
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest"
import { render, act, fireEvent, waitFor, within } from "@testing-library/react"
import { KeyScope } from "@/contexts/KeyScope"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import type { CanvasAttachment, CanvasDocument } from "@/lib/domain/canvasDocument"
import { CompanionCanvas } from "@/features/editor/canvas/CompanionCanvas"
import { type ChangeEvent, watchDocumentLists, onFileChange, onFileMove, announceFileMove, announceFileRemoval, type FileMove } from "@/lib/client"

const noop = () => {}

/** Provides a tab whose frontmost state is `value`. */
function TabActiveProvider({ value, children }: { value: boolean; children: React.ReactNode }) {
  const tab: TabContextValue = {
    tab: { id: "t1", chatId: "c1", historyFile: null, title: null, config: DEFAULT_TAB_CONFIG, projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false },
    isActive: value,
    setModeLabel: noop,
    updateConfig: noop,
    hideItem: noop, dropItem: noop,
    setWorkspaceItem: noop,
    setHistoryFile: noop,
    setTitle: noop,
  }
  return <TabContext.Provider value={tab}>{children}</TabContext.Provider>
}

const renders = vi.hoisted(() => ({ pdf: 0, markdown: 0 }))
vi.mock("@/features/editor/pdf/LazyAnnotatedPdfViewer", () => ({
  LazyAnnotatedPdfViewer: ({ initialPage = 1, onPageChange }: { initialPage?: number; onPageChange?: (page: number) => void }) => {
    renders.pdf++
    return <button type="button" data-testid="pdf-viewer" onClick={() => onPageChange?.(4)}>{initialPage}</button>
  },
}))
// Memoized like the real renderer, so a note re-renders its markdown only when its props change.
vi.mock("@/components/content/LaTeXMarkdown", async () => ({
  LaTeXMarkdown: (await import("react")).memo(function LaTeXMarkdown({ content }: { content: string }) {
    renders.markdown++
    return <div data-testid="document-markdown">{content}</div>
  }),
}))
vi.mock("@/components/content/PlotElement", () => ({
  PlotElement: ({ figure }: { figure: unknown }) => <div data-testid="document-plot">{JSON.stringify(figure)}</div>,
}))
// The architecture window and the text editor have their own tests; here they only report what the canvas hands them.
vi.mock("@/features/editor/architecture/LazyArchitectureWindow", () => ({
  LazyArchitectureWindow: ({ path, onNavigate }: { path: string; onNavigate: (path: string) => void }) =>
    <button type="button" data-testid="architecture-window" onClick={() => onNavigate("graph/proj/backend/backend.c4")}>{path}</button>,
}))
vi.mock("@/features/editor/DocumentEditor", () => ({
  DocumentEditor: ({ path }: { path: string }) => <div data-testid="text-editor">{path}</div>,
}))
const api = vi.hoisted(() => ({
  canvasEndpoint: (key: string) => key,
  sharedCanvasEndpoint: (secret: string) => secret,
  writeBinaryDocument: vi.fn(),
  listProjectDocuments: vi.fn(async () => [{ path: "project/proj/document/notes.canvas", name: "notes.canvas", mime: "application/json" }]),
  loadFileViewerText: vi.fn(async () => ""),
  listNotes: vi.fn(async () => [] as { path: string; name: string; mime: string }[]),
  writeDocument: vi.fn<typeof import("@/lib/client/api").writeDocument>(async () => ({ path: "project/proj/document/notes.canvas", name: "notes.canvas", mime: "application/json" })),
  renameDocument: vi.fn(async (_slug: string, path: string, name: string) => ({ path, name: `${name}.md`, mime: "text/markdown", changed: [] as string[] })),
  removeDocument: vi.fn<typeof import("@/lib/client/api/documents").removeDocument>(async () => []),
  ApiError: class ApiError extends Error {
    status: number
    constructor(message: string, status: number) {
      super(message)
      this.status = status
    }
  },
}))
vi.mock("@/lib/client/api", () => {
  const { renameDocument: _rename, removeDocument: _remove, ...publicApi } = api
  return publicApi
})
vi.mock("@/lib/client/api/documents", () => ({ renameDocument: api.renameDocument, removeDocument: api.removeDocument }))

const collaboration = vi.hoisted(() => {
  const replace = vi.fn()
  const retry = vi.fn()
  return {
    replace,
    retry,
    useCollaborativeCanvas: vi.fn<() => {
      document: CanvasDocument | null
      replace: typeof replace
      retry: typeof retry
      status: string
    }>(() => ({
      document: { version: 1, frames: [], strokes: [], attachments: [], texts: [] },
      replace,
      retry,
      status: "ready",
    })),
  }
})
vi.mock("@/features/editor/canvas/useCollaborativeCanvas", () => collaboration)
const changes = vi.hoisted(() => ({ listeners: new Set<(event: ChangeEvent) => void>() }))
vi.mock("@/lib/client/streams/changes", () => ({
  syncCursorReady: () => Promise.resolve(),
  subscribeToChanges: (listener: (event: ChangeEvent) => void) => {
    changes.listeners.add(listener)
    return () => { changes.listeners.delete(listener) }
  },
}))

import { CanvasEditor } from "@/features/editor/canvas/CanvasEditor"
import { SharedCanvas } from "@/features/editor/canvas/SharedCanvas"
import { FileCanvasEditor } from "@/features/editor/canvas/FileCanvasEditor"
import { emptyCanvasDoc, parseCanvasDoc, serializeCanvasDoc } from "@/lib/domain/canvasDocument"

class RO {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver ??= RO as unknown as typeof ResizeObserver

function Harness({ seen, slug, active = true, initialDoc = emptyCanvasDoc() }: { seen: CanvasDocument[]; slug?: string; active?: boolean; initialDoc?: CanvasDocument }) {
  const [doc, setDoc] = useState<CanvasDocument>(initialDoc)
  seen.push(doc)
  return (
    <UndoDeleteProvider>
      <TabActiveProvider value={active}>
        <CanvasEditor doc={doc} onChange={setDoc} slug={slug} docPath="project/proj/document/host.canvas" />
      </TabActiveProvider>
    </UndoDeleteProvider>
  )
}

/** A canvas with a text field beside it that takes image pastes itself, as the chat composer does. */
function ComposerHarness({ seen }: { seen: CanvasDocument[] }) {
  return (
    <>
      <Harness seen={seen} slug="proj" />
      <textarea data-testid="composer" onPaste={(e) => e.preventDefault()} />
    </>
  )
}

function pasteImage(target: EventTarget) {
  const item = { type: "image/png", getAsFile: () => new File(["fake"], "pasted.png", { type: "image/png" }) }
  const paste = Object.assign(new Event("paste", { bubbles: true, cancelable: true }), { clipboardData: { items: [item] } })
  return act(async () => { target.dispatchEvent(paste) })
}

function CollaborativeHarness({ seen }: { seen: CanvasDocument[] }) {
  const [doc, setDoc] = useState<CanvasDocument>(emptyCanvasDoc())
  seen.push(doc)
  return (
    <UndoDeleteProvider>
    <TabActiveProvider value={true}>
      <CanvasEditor doc={doc} onChange={setDoc} docPath="project/proj/document/host.canvas" />
      <button
        type="button"
        onClick={() => setDoc((current) => ({
          ...current,
          frames: [...current.frames, { id: "remote-frame", kind: "page", x: 100, y: 100, width: 794 }],
        }))}
      >
        Remote add
      </button>
      <button
        type="button"
        onClick={() => setDoc((current) => ({
          ...current,
          frames: current.frames.map((frame) => frame.id === "remote-frame" ? frame : { ...frame, width: 999 }),
        }))}
      >
        Remote update
      </button>
    </TabActiveProvider>
    </UndoDeleteProvider>
  )
}

const toolbarButton = (c: HTMLElement, label: string) => c.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`)!
const latest = (seen: CanvasDocument[]) => seen[seen.length - 1]!

/** The attachment as a window of `kind`, failing the test when it is another kind. */
function ofKind<K extends CanvasAttachment["kind"]>(att: CanvasAttachment | undefined, kind: K): Extract<CanvasAttachment, { kind: K }> {
  if (att?.kind !== kind) throw new Error(`expected a ${kind} attachment`)
  return att as Extract<CanvasAttachment, { kind: K }>
}

function addPage(container: HTMLElement) {
  act(() => { toolbarButton(container, "Add to canvas").click() }) // open the + menu
  const item = Array.from(container.querySelectorAll("button")).find((b) => b.textContent === "Page")!
  act(() => { item.click() })
}

describe("canvas schema", () => {
  it("assigns UUIDs to legacy strokes while preserving existing IDs", () => {
    const doc = parseCanvasDoc(JSON.stringify({
      version: 1,
      frames: [],
      strokes: [
        { points: [[0, 0]], color: "#000", width: 2 },
        { id: "kept", points: [[1, 1]], color: "#000", width: 2 },
      ],
      attachments: [],
      texts: [],
    }))

    expect(doc.strokes[0]!.id).toMatch(/^[0-9a-f-]{36}$/)
    expect(doc.strokes[1]!.id).toBe("kept")
  })
})

describe("canvas history", () => {
  it("undoes a frame add — not just strokes", () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} />)

    expect(latest(seen).frames).toHaveLength(0)
    expect(toolbarButton(container, "Undo")).toBeDisabled() // nothing to undo yet

    addPage(container)
    expect(latest(seen).frames).toHaveLength(1)
    expect(toolbarButton(container, "Undo")).not.toBeDisabled()

    // the ordering bug would leave the page in place here
    act(() => { toolbarButton(container, "Undo").click() })
    expect(latest(seen).frames).toHaveLength(0)

    act(() => { toolbarButton(container, "Redo").click() })
    expect(latest(seen).frames).toHaveLength(1)
  })

  it("does not undo or redo entities added or changed remotely after a local gesture", () => {
    const seen: CanvasDocument[] = []
    const { container, getByText } = render(<CollaborativeHarness seen={seen} />)

    addPage(container)
    act(() => { fireEvent.click(getByText("Remote add")) })
    act(() => { fireEvent.click(getByText("Remote update")) })

    act(() => { toolbarButton(container, "Undo").click() })
    expect(latest(seen).frames).toHaveLength(2)
    expect(latest(seen).frames).toEqual(expect.arrayContaining([
      expect.objectContaining({ id: "remote-frame" }),
      expect.objectContaining({ width: 999 }),
    ]))

    act(() => { toolbarButton(container, "Redo").click() })
    expect(latest(seen).frames).toHaveLength(2)
    expect(latest(seen).frames).toEqual(expect.arrayContaining([
      expect.objectContaining({ id: "remote-frame" }),
      expect.objectContaining({ width: 999 }),
    ]))
  })

  it("stacks and unwinds multiple mutations in order", () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} />)

    addPage(container)
    addPage(container)
    addPage(container)
    expect(latest(seen).frames).toHaveLength(3)

    for (const remaining of [2, 1, 0]) {
      act(() => { toolbarButton(container, "Undo").click() })
      expect(latest(seen).frames).toHaveLength(remaining)
    }
    expect(toolbarButton(container, "Undo")).toBeDisabled()
  })

  // Ctrl+Shift+Z arrives with e.key === "Z" (shift uppercases it), so a case-sensitive
  // match on "z" left it dead — and with it the only redo shortcut browsers agree on.
  it("redoes from the keyboard, Ctrl+Y or Ctrl+Shift+Z", () => {
    const press = (key: string, shiftKey = false) => act(() => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key, ctrlKey: true, shiftKey, bubbles: true }))
    })
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} />)

    addPage(container)
    press("z")
    expect(latest(seen).frames).toHaveLength(0)
    press("y")
    expect(latest(seen).frames).toHaveLength(1)

    press("z")
    expect(latest(seen).frames).toHaveLength(0)
    press("Z", true)
    expect(latest(seen).frames).toHaveLength(1)
  })

  it("drops the redo stack once a new mutation lands", () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} />)

    addPage(container)
    act(() => { toolbarButton(container, "Undo").click() })
    expect(toolbarButton(container, "Redo")).not.toBeDisabled()

    addPage(container)
    expect(toolbarButton(container, "Redo")).toBeDisabled()
  })
})

// Backgrounded canvas tabs stay mounted and must ignore keys meant for another tab.
describe("background tab isolation", () => {
  const press = (key: string) => act(() => {
    window.dispatchEvent(new KeyboardEvent("keydown", { key, ctrlKey: true, bubbles: true }))
  })

  it("ignores Ctrl+Z from a backgrounded canvas tab", () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} active={false} />)

    addPage(container)
    expect(latest(seen).frames).toHaveLength(1)

    press("z")
    expect(latest(seen).frames).toHaveLength(1) // still there — the tab isn't active
  })

  it("ignores a paste meant for another tab", async () => {
    api.writeBinaryDocument.mockResolvedValue({ path: "project/proj/document/pasted.png", name: "pasted.png", mime: "image/png" })
    const file = new File(["fake"], "pasted.png", { type: "image/png" })
    const item = { type: "image/png", getAsFile: () => file }
    const dispatchPaste = () => act(() => {
      window.dispatchEvent(Object.assign(new Event("paste", { bubbles: true, cancelable: true }), { clipboardData: { items: [item] } }))
    })

    const seen: CanvasDocument[] = []
    render(<Harness seen={seen} slug="proj" active={false} />)
    dispatchPaste()
    expect(api.writeBinaryDocument).not.toHaveBeenCalled()

    render(<Harness seen={seen} slug="proj" active />)
    dispatchPaste()
    expect(api.writeBinaryDocument).toHaveBeenCalledTimes(1)
  })
})

describe("keyboard text entry", () => {
  it("starts one focused text note at the pointer and keeps the first edit undoable as one action", () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} />)
    const surface = container.querySelector("[tabindex=\"0\"]") as HTMLDivElement

    act(() => {
      fireEvent(surface, new MouseEvent("pointermove", { bubbles: true, clientX: 100, clientY: 50 }))
      fireEvent.keyDown(surface, { key: "H" })
    })

    const note = container.querySelector("textarea") as HTMLTextAreaElement
    expect(latest(seen).texts).toMatchObject([{ x: 200, y: 100, text: "H" }])
    expect(note).toHaveFocus()

    act(() => { fireEvent.change(note, { target: { value: "Hi" } }) })
    act(() => { toolbarButton(container, "Undo").click() })
    expect(latest(seen).texts).toHaveLength(0)
  })

  it("puts the caret behind the first letter of a new note, and leaves it at the start of a reopened one", () => {
    const { container } = render(<Harness seen={[]} />)
    const surface = container.querySelector("[tabindex=\"0\"]") as HTMLDivElement

    act(() => { fireEvent.keyDown(surface, { key: "h" }) })
    const note = container.querySelector("textarea") as HTMLTextAreaElement
    expect(note).toHaveFocus()
    expect([note.selectionStart, note.selectionEnd]).toEqual([1, 1])

    act(() => { fireEvent.keyDown(note, { key: "Enter" }) })
    act(() => { fireEvent.click(container.querySelector("[data-testid=\"document-markdown\"]") as HTMLElement) })
    const reopened = container.querySelector("textarea") as HTMLTextAreaElement
    expect(reopened).toHaveFocus()
    expect([reopened.selectionStart, reopened.selectionEnd]).toEqual([0, 0])
  })

  it("leaves Space and Tab to the tab picker and tab switching", () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} />)
    const surface = container.querySelector("[tabindex=\"0\"]") as HTMLDivElement
    let spaceKept = true
    act(() => {
      spaceKept = fireEvent.keyDown(surface, { key: " ", code: "Space" })
      fireEvent.keyDown(surface, { key: "Tab" })
    })
    expect(spaceKept).toBe(true)
    expect(container.querySelector("textarea")).toBeNull()
  })

  it("closes text notes with Enter while Ctrl+Enter keeps the native line break", () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} />)
    const surface = container.querySelector("[tabindex=\"0\"]") as HTMLDivElement

    act(() => { fireEvent.keyDown(surface, { key: "H" }) })
    const note = container.querySelector("textarea") as HTMLTextAreaElement

    act(() => { fireEvent.keyDown(note, { key: "Enter" }) })
    expect(container.querySelector("textarea")).toBeNull()

    const preview = container.querySelector("[data-testid=\"document-markdown\"]") as HTMLElement
    act(() => { fireEvent.click(preview) })
    const reopened = container.querySelector("textarea") as HTMLTextAreaElement
    expect(reopened).toHaveFocus()
    expect(fireEvent.keyDown(reopened, { key: "Enter", ctrlKey: true })).toBe(true)
    expect(reopened).toHaveFocus()
    act(() => { fireEvent.change(reopened, { target: { value: "H\nI" } }) })
    expect(latest(seen).texts[0]!.text).toBe("H\nI")
  })
})

describe("Escape inside a canvas overlay", () => {
  it("blurs the focused text note first, then closes the overlay", async () => {
    const onClose = vi.fn()
    const { container } = render(
      <UndoDeleteProvider>
        <TabActiveProvider value>
          <FileCanvasEditor path="project/proj/document/overlay.canvas" slug="proj" onClose={onClose} />
        </TabActiveProvider>
      </UndoDeleteProvider>,
    )
    const surface = await waitFor(() => {
      const found = container.querySelector<HTMLDivElement>("[tabindex=\"0\"]")
      expect(found).not.toBeNull()
      return found!
    })
    act(() => { fireEvent.keyDown(surface, { key: "H" }) })
    const note = container.querySelector("textarea") as HTMLTextAreaElement
    expect(note).toHaveFocus()

    act(() => { fireEvent.keyDown(note, { key: "Escape" }) })
    expect(container.querySelector("textarea")).toBeNull()
    expect(onClose).not.toHaveBeenCalled()

    act(() => { fireEvent.keyDown(document.body, { key: "Escape" }) })
    expect(onClose).toHaveBeenCalledTimes(1)
  })
})

describe("nested canvas", () => {
  const addCanvas = (container: HTMLElement) => {
    act(() => { toolbarButton(container, "Add to canvas").click() })
    const item = Array.from(container.querySelectorAll("button")).find((b) => b.textContent === "New canvas")!
    act(() => { item.click() })
  }

  it("routes edits into the nested document, not the parent", () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} />)

    addCanvas(container)
    addPage(container.querySelector("[data-canvas-attachment]") as HTMLElement)

    expect(latest(seen).frames).toHaveLength(0)
    expect(ofKind(latest(seen).attachments[0], "canvas").canvas!.frames).toHaveLength(1)
  })

  const nestedDoc = (seen: CanvasDocument[]) => ofKind(latest(seen).attachments[0], "canvas").canvas!
  const renderNested = () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} />)
    const hostSurface = container.querySelector<HTMLElement>("[tabindex='0']")!
    addCanvas(container)
    const nested = container.querySelector<HTMLElement>("[data-canvas-attachment]")!
    const nestedSurface = nested.querySelector<HTMLElement>("[tabindex='0']")!
    return { seen, container, hostSurface, nested, nestedSurface }
  }

  it("starts a typed note on the nested canvas only", () => {
    const { seen, nestedSurface } = renderNested()

    act(() => { fireEvent.keyDown(nestedSurface, { key: "H" }) })

    expect(latest(seen).texts).toHaveLength(0)
    expect(nestedDoc(seen).texts).toMatchObject([{ text: "H" }])
  })

  it("adds no note to the host for a key pressed on the nested toolbar", () => {
    const { seen, nested } = renderNested()

    act(() => { fireEvent.keyDown(toolbarButton(nested, "Undo"), { key: "H" }) })

    expect(latest(seen).texts).toHaveLength(0)
  })

  it.each([
    { pressedOn: "nested", hostFrames: 1, nestedFrames: 0 },
    { pressedOn: "host", hostFrames: 0, nestedFrames: 1 },
    { pressedOn: "page body", hostFrames: 0, nestedFrames: 1 },
  ])("undoes and redoes one canvas when pressed on the $pressedOn", ({ pressedOn, hostFrames, nestedFrames }) => {
    const { seen, container, hostSurface, nested, nestedSurface } = renderNested()
    addPage(nested)
    addPage(container)
    const target = pressedOn === "nested" ? nestedSurface : pressedOn === "host" ? hostSurface : document.body

    act(() => { fireEvent.keyDown(target, { key: "z", ctrlKey: true }) })
    expect(latest(seen).frames).toHaveLength(hostFrames)
    expect(nestedDoc(seen).frames).toHaveLength(nestedFrames)

    act(() => { fireEvent.keyDown(target, { key: "y", ctrlKey: true }) })
    expect(latest(seen).frames).toHaveLength(1)
    expect(nestedDoc(seen).frames).toHaveLength(1)
  })

  it("survives a save/load round-trip", () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} />)

    addCanvas(container)
    addPage(container.querySelector("[data-canvas-attachment]") as HTMLElement)

    const reloaded = parseCanvasDoc(serializeCanvasDoc(latest(seen)))
    expect(ofKind(reloaded.attachments[0], "canvas").canvas!.frames).toHaveLength(1)
  })
})

describe("text fields and the canvas's window keys", () => {
  beforeEach(() => {
    api.writeBinaryDocument.mockReset()
    api.writeBinaryDocument.mockResolvedValue({ path: "project/proj/document/pasted.png", name: "pasted.png", mime: "image/png" })
  })

  it("leaves undo and a handled image paste to a composer beside the canvas", async () => {
    const seen: CanvasDocument[] = []
    const { container, getByTestId } = render(<ComposerHarness seen={seen} />)
    addPage(container)
    const composer = getByTestId("composer")

    expect(fireEvent.keyDown(composer, { key: "z", ctrlKey: true })).toBe(true)
    await pasteImage(composer)

    expect(latest(seen).frames).toMatchObject([{ kind: "page" }])
    expect(api.writeBinaryDocument).not.toHaveBeenCalled()
  })

  it("leaves undo to a focused text note but still takes its image paste", async () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} slug="proj" />)
    act(() => { fireEvent.keyDown(container.querySelector("[tabindex='0']")!, { key: "H" }) })
    const note = container.querySelector("textarea")!

    expect(fireEvent.keyDown(note, { key: "z", ctrlKey: true })).toBe(true)
    expect(latest(seen).texts).toHaveLength(1)

    await pasteImage(note)
    expect(latest(seen).frames).toMatchObject([{ kind: "image", path: "project/proj/document/pasted.png" }])
  })
})

describe("a canvas in a window beside the tab's canvas", () => {
  function CompanionHarness({ onChange }: { onChange: (doc: CanvasDocument) => void }) {
    const [doc, setDoc] = useState(() => emptyCanvasDoc())
    return <UndoDeleteProvider><KeyScope data-testid="companion"><button>pill</button><CanvasEditor doc={doc} onChange={(next) => { setDoc(next); onChange(next) }} slug="proj" /></KeyScope></UndoDeleteProvider>
  }
  function renderBoth() {
    const own: CanvasDocument[] = []
    const beside: CanvasDocument[] = []
    const { container, getByTestId } = render(<><div data-testid="own"><Harness seen={own} slug="proj" /></div><CompanionHarness onChange={(doc) => beside.push(doc)} /></>)
    const companion = getByTestId("companion")
    return { own, beside, container, ownRoot: getByTestId("own"), companion, companionSurface: companion.querySelector("[tabindex='0']")! }
  }

  it("undoes only the canvas the key was pressed in, the tab's one from the page body", () => {
    const { own, beside, ownRoot, companion, companionSurface } = renderBoth()
    addPage(ownRoot)
    addPage(companion)

    act(() => { fireEvent.keyDown(companionSurface, { key: "z", ctrlKey: true }) })
    expect(latest(beside).frames).toHaveLength(0)
    expect(latest(own).frames).toHaveLength(1)

    act(() => { fireEvent.keyDown(companionSurface, { key: "y", ctrlKey: true }) })
    act(() => { fireEvent.keyDown(document.body, { key: "z", ctrlKey: true }) })
    expect(latest(beside).frames).toHaveLength(1)
    expect(latest(own).frames).toHaveLength(0)
  })

  it("keeps the keys once its focus is gone, until something outside is used", () => {
    const { own, beside, ownRoot, companion, companionSurface } = renderBoth()
    addPage(ownRoot)
    addPage(companion)
    fireEvent.pointerDown(companionSurface)
    act(() => { fireEvent.keyDown(companionSurface, { key: "a" }) })
    const note = companion.querySelector("textarea")!
    act(() => { note.focus() })
    fireEvent.keyDown(note, { key: "Enter" })
    expect(document.body).toHaveFocus()

    const pen = toolbarButton(companion, "Pen")
    act(() => { pen.click() })
    act(() => { fireEvent.keyDown(document.body, { key: "Escape" }) })
    expect(pen).toHaveAttribute("aria-pressed", "false")

    act(() => { fireEvent.keyDown(document.body, { key: "z", ctrlKey: true }) })
    act(() => { fireEvent.keyDown(document.body, { key: "z", ctrlKey: true }) })
    expect(latest(beside).texts).toHaveLength(0)
    expect(latest(beside).frames).toHaveLength(0)
    expect(latest(own).frames).toHaveLength(1)

    fireEvent.pointerDown(ownRoot)
    act(() => { fireEvent.keyDown(document.body, { key: "z", ctrlKey: true }) })
    expect(latest(own).frames).toHaveLength(0)
  })

  it("takes undo, paste and Escape pressed on its tools, which lie outside the drawing", async () => {
    api.writeBinaryDocument.mockResolvedValue({ path: "project/proj/document/pasted.png", name: "pasted.png", mime: "image/png" })
    const { own, beside, ownRoot, companion } = renderBoth()
    const pill = within(companion).getByText("pill")
    addPage(ownRoot)
    addPage(companion)
    act(() => { fireEvent.keyDown(pill, { key: "z", ctrlKey: true }) })
    expect(latest(beside).frames).toHaveLength(0)

    await pasteImage(pill)
    expect(latest(beside).frames).toHaveLength(1)
    expect(latest(own).frames).toHaveLength(1)

    const pen = toolbarButton(companion, "Pen")
    act(() => { pen.click() })
    expect(pen).toHaveAttribute("aria-pressed", "true")
    act(() => { fireEvent.keyDown(pill, { key: "Escape" }) })
    expect(pen).toHaveAttribute("aria-pressed", "false")
  })

  it("draws its tools in its own pills, where the keys are its own too", () => {
    const own: CanvasDocument[] = []
    const { getByTestId, container } = render(
      <UndoDeleteProvider><div data-testid="own"><Harness seen={own} slug="proj" /></div><KeyScope><CompanionCanvas path="note/beside.canvas" projectSlug={null} /></KeyScope></UndoDeleteProvider>,
    )
    addPage(getByTestId("own"))
    const pills = container.querySelector<HTMLElement>("[data-canvas-bar]")!
    const pen = toolbarButton(pills, "Pen")
    act(() => { pen.click() })

    act(() => { fireEvent.keyDown(pen, { key: "z", ctrlKey: true }) })
    expect(latest(own).frames).toHaveLength(1)
    act(() => { fireEvent.keyDown(pen, { key: "Escape" }) })
    expect(pen).toHaveAttribute("aria-pressed", "false")
  })

  it("takes an image pasted inside it, and no other", async () => {
    api.writeBinaryDocument.mockResolvedValue({ path: "project/proj/document/pasted.png", name: "pasted.png", mime: "image/png" })
    const { own, beside, companionSurface } = renderBoth()

    await pasteImage(companionSurface)
    expect(latest(beside).frames).toHaveLength(1)
    expect(own.at(-1)?.frames ?? []).toHaveLength(0)

    await pasteImage(document.body)
    expect(latest(beside).frames).toHaveLength(1)
    expect(latest(own).frames).toHaveLength(1)
  })

  it("leaves an Escape pressed outside it to the page while its pen is out", () => {
    const { getByTestId } = render(<CompanionHarness onChange={() => {}} />)
    const heard = vi.fn()
    document.addEventListener("keydown", heard)
    act(() => { toolbarButton(getByTestId("companion"), "Pen").click() })

    fireEvent.keyDown(document.body, { key: "Escape" })
    expect(heard).toHaveBeenCalledTimes(1)
    act(() => { fireEvent.keyDown(getByTestId("companion").querySelector("[tabindex='0']")!, { key: "Escape" }) })
    expect(heard).toHaveBeenCalledTimes(1)
    document.removeEventListener("keydown", heard)
  })
})

describe("nested canvas file", () => {
  const openCanvas = async (container: HTMLElement, name: string) => {
    act(() => { toolbarButton(container, "Add to canvas").click() })
    await act(async () => {})
    const item = Array.from(container.querySelectorAll("button")).find((b) => b.textContent === name)!
    act(() => { item.click() })
  }

  it("opens a project canvas as a window holding only its path", async () => {
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} slug="proj" />)

    await openCanvas(container, "notes.canvas")
    const [att] = latest(seen).attachments
    expect(att).toMatchObject({ kind: "canvas", path: "project/proj/document/notes.canvas" })
    expect(ofKind(att, "canvas").canvas).toBeUndefined()
    expect(collaboration.useCollaborativeCanvas).toHaveBeenCalledWith("project/proj/document/notes.canvas")
  })

  it("does not fall back to generic writes when collaboration loading fails", async () => {
    api.writeDocument.mockClear()
    collaboration.useCollaborativeCanvas.mockReturnValueOnce({
      document: null,
      replace: collaboration.replace,
      retry: collaboration.retry,
      status: "error",
    })
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} slug="proj" />)

    await openCanvas(container, "notes.canvas")
    expect(container.querySelector("[data-canvas-attachment]")!.textContent).toMatch(/Failed to load/i)
    expect(api.writeDocument).not.toHaveBeenCalled()
  })
})

describe("PDF attachments", () => {
  it("persists the selected page and restores it when reopening", () => {
    const doc: CanvasDocument = {
      ...emptyCanvasDoc(),
      attachments: [{ id: "pdf-1", kind: "pdf", path: "project/proj/document/reference.pdf", x: 0, y: 0, width: 500 }],
    }
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} initialDoc={doc} />)
    const viewer = container.querySelector("[data-testid=\"pdf-viewer\"]") as HTMLButtonElement

    expect(viewer).toHaveTextContent("1")
    act(() => { viewer.click() })
    expect(ofKind(latest(seen).attachments[0], "pdf").page).toBe(4)

    addPage(container)
    act(() => { toolbarButton(container, "Undo").click() })
    expect(ofKind(latest(seen).attachments[0], "pdf").page).toBe(4)

    const restored = parseCanvasDoc(serializeCanvasDoc(latest(seen)))
    const reopened = render(<Harness seen={[]} initialDoc={restored} />)
    expect(reopened.container.querySelector("[data-testid=\"pdf-viewer\"]")).toHaveTextContent("4")
  })
})

describe("followed files", () => {
  const folder = "project/proj/document/sub"
  const initialDoc: CanvasDocument = {
    ...emptyCanvasDoc(),
    frames: [{ id: "image", kind: "image", x: 0, y: 0, width: 300, path: `${folder}/old.png` }],
    attachments: [{ id: "pdf", kind: "pdf", path: `${folder}/old.pdf`, x: 0, y: 400, width: 300 }],
    texts: [{ id: "note", x: 500, y: 0, width: 240, height: 80, text: "note", color: "#000", size: 16 }],
  }
  const announceChange = (event: Pick<ChangeEvent, "resource_key" | "operation" | "moved_to">) => {
    for (const listener of changes.listeners) listener({ seq: 1, resource_kind: "document", version: null, device_id: "other", ...event })
  }

  it.each([
    ["this device", (from: string, to: string) => announceFileMove({ from, to })],
    ["another device", (from: string, to: string) => announceChange({ resource_key: from, operation: "move", moved_to: to })],
  ])("follows a rename announced by %s, outside undo", (_, rename) => {
    const seen: CanvasDocument[] = []
    const { container, getByTestId } = render(<Harness seen={seen} slug="proj" initialDoc={initialDoc} />)
    // A reopened note holds a gesture that has not written yet
    act(() => { fireEvent.click(getByTestId("document-markdown")) })

    act(() => {
      rename(`${folder}/old.pdf`, `${folder}/new.pdf`)
      rename(`${folder}/old.png`, `${folder}/new.png`)
    })
    expect(toolbarButton(container, "Undo")).toBeDisabled()
    act(() => { fireEvent.click(getByTestId("pdf-viewer")) })

    expect(latest(seen).attachments[0]).toMatchObject({ path: `${folder}/new.pdf`, page: 4 })
    expect(latest(seen).frames[0]!.path).toBe(`${folder}/new.png`)
  })

  it.each([
    ["file, removed on this device", () => { announceFileRemoval(`${folder}/old.pdf`); announceFileRemoval(`${folder}/old.png`) }],
    ["folder, removed on another device", () => announceChange({ resource_key: folder, operation: "delete" })],
  ])("drops the windows and frames of a removed %s", (_, remove) => {
    const seen: CanvasDocument[] = []
    render(<Harness seen={seen} slug="proj" initialDoc={initialDoc} />)

    act(() => { remove() })

    expect(latest(seen).attachments).toEqual([])
    expect(latest(seen).frames).toEqual([])
  })

  it("drops the window of a file the add menu deletes, also one only unlinked from the project", async () => {
    const path = "project/proj/document/kept.md"
    api.listProjectDocuments.mockResolvedValueOnce([{ path, name: "kept.md", mime: "text/markdown" }])
    api.removeDocument.mockResolvedValueOnce([])
    api.removeDocument.mockClear()
    const seen: CanvasDocument[] = []
    const { container, getByLabelText } = render(<Harness seen={seen} slug="proj" initialDoc={{ ...emptyCanvasDoc(), attachments: [{ id: "kept", kind: "document", path, x: 0, y: 0, width: 720 }] }} />)
    act(() => { toolbarButton(container, "Add to canvas").click() })
    await act(async () => {})

    vi.useFakeTimers()
    try {
      fireEvent.click(getByLabelText("Delete kept.md"))
      await act(async () => { vi.advanceTimersByTime(6000) })
    } finally {
      vi.useRealTimers()
    }

    expect(latest(seen).attachments).toEqual([])
    api.removeDocument.mockClear()
  })

  it("leaves a share link's visitor off the owner's change feed", () => {
    changes.listeners.clear()
    render(
      <UndoDeleteProvider>
        <SharedCanvas secret="secret" />
      </UndoDeleteProvider>,
    )
    expect(changes.listeners.size).toBe(0)
  })
})

describe("panning", () => {
  // jsdom has no PointerEvent: without it the canvas never sees that a mouse pans
  beforeEach(() => vi.stubGlobal("PointerEvent", class extends MouseEvent {
    pointerType: string
    constructor(type: string, init: PointerEventInit = {}) { super(type, init); this.pointerType = init.pointerType ?? "" }
  }))
  afterEach(() => vi.unstubAllGlobals())

  it("moves attachment windows and notes without re-rendering their bodies", () => {
    const doc: CanvasDocument = {
      ...emptyCanvasDoc(),
      attachments: [{ id: "pdf-1", kind: "pdf", path: "project/proj/document/reference.pdf", x: 0, y: 0, width: 500 }],
      texts: [{ id: "note-1", x: 0, y: 600, width: 200, height: 40, text: "note", color: "#000", size: 16 }],
    }
    const { container } = render(<Harness seen={[]} initialDoc={doc} />)
    const surface = container.querySelector<HTMLElement>("[tabindex=\"0\"]")!
    const note = container.querySelector<HTMLElement>("[data-testid=\"document-markdown\"]")!.parentElement!.parentElement!
    surface.setPointerCapture = noop
    fireEvent.pointerDown(surface, { button: 0, pointerType: "mouse", clientX: 0, clientY: 0 })
    renders.pdf = 0
    renders.markdown = 0
    for (let i = 1; i <= 20; i++) fireEvent.pointerMove(surface, { pointerType: "mouse", clientX: i * 5, clientY: i * 3 })
    fireEvent.pointerUp(surface, { pointerType: "mouse" })

    expect(note.closest<HTMLElement>(".origin-top-left")!.style.transform).toBe("translate(100px, 60px) scale(1)")
    expect(renders).toEqual({ pdf: 0, markdown: 0 })
  })
})

describe("document attachments", () => {
  it("lists a generated markdown artifact and adds it as a document attachment", async () => {
    api.listProjectDocuments.mockResolvedValueOnce([
      { path: "project/proj/document/summary.md", name: "summary.md", mime: "text/markdown" },
    ])
    api.loadFileViewerText.mockResolvedValueOnce("# Summary\n\nGenerated notes.")
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} slug="proj" />)

    act(() => { toolbarButton(container, "Add to canvas").click() })
    await act(async () => {})

    const item = Array.from(container.querySelectorAll("button")).find((b) => b.textContent === "summary.md")
    expect(item).toBeTruthy()
    act(() => { item!.click() })

    expect(latest(seen).attachments).toHaveLength(1)
    expect(latest(seen).attachments[0]!.kind).toBe("document")
    expect(latest(seen).attachments[0]!.path).toBe("project/proj/document/summary.md")

    await act(async () => {})
    expect(container.textContent).toContain("Generated notes.")
  })

  it("adds an Architecture window that remembers the file it moves to", async () => {
    const seen: CanvasDocument[] = []
    const { container, getByTestId } = render(<Harness seen={seen} slug="proj" />)

    act(() => { toolbarButton(container, "Add to canvas").click() })
    await act(async () => {})
    act(() => { Array.from(container.querySelectorAll("button")).find((b) => b.textContent === "Architecture")!.click() })
    expect(latest(seen).attachments[0]).toMatchObject({ kind: "architecture-graph", path: "graph/proj/" })

    act(() => { getByTestId("architecture-window").click() })
    expect(latest(seen).attachments[0]!.path).toBe("graph/proj/backend/backend.c4")
  })

  it("names a document's file on a header edit without moving it, but only retitles an architecture window", async () => {
    const seen: CanvasDocument[] = []
    const initialDoc: CanvasDocument = {
      version: 1, frames: [], strokes: [], texts: [],
      attachments: [
        { id: "mindmap", kind: "document", path: "project/proj/document/mindmap.md", x: 0, y: 0, width: 720, height: 480 },
        { id: "graph", kind: "architecture-graph", path: "graph/proj/model.c4", x: 0, y: 500, width: 720, height: 480 },
      ],
    }
    const { container, getByText } = render(<Harness seen={seen} slug="proj" initialDoc={initialDoc} />)

    fireEvent.doubleClick(getByText("mindmap.md"))
    let input = container.querySelector("input")!
    fireEvent.change(input, { target: { value: "Research map" } })
    fireEvent.blur(input)
    await waitFor(() => expect(latest(seen).attachments[0]).toMatchObject({
      path: "project/proj/document/mindmap.md", title: "Research map",
    }))
    expect(api.renameDocument).toHaveBeenLastCalledWith("proj", "project/proj/document/mindmap.md", "Research map")

    api.renameDocument.mockClear()
    fireEvent.doubleClick(getByText("Architecture"))
    input = container.querySelector("input")!
    fireEvent.change(input, { target: { value: "System design" } })
    fireEvent.blur(input)
    await waitFor(() => expect(latest(seen).attachments[1]).toMatchObject({
      path: "graph/proj/model.c4", title: "System design",
    }))
    expect(api.renameDocument).not.toHaveBeenCalled()
  })

  it("renames and deletes documents from the add menu, its list following the project's changes and attachments keeping the renamed file's key", async () => {
    const plot = { path: "project/proj/document/sandbox_plot-toolu_1.plot.json", name: "sandbox_plot-toolu_1.plot.json", mime: "application/json" }
    const diagram = { path: "project/proj/document/diagram-toolu_2.md", name: "diagram-toolu_2.md", mime: "text/markdown" }
    const renamedList = [{ ...plot, name: "Loss.plot.json" }, diagram]
    // Read once when the menu opens, then by the rename and by its catalog change.
    api.listProjectDocuments.mockResolvedValueOnce([plot, diagram]).mockResolvedValueOnce(renamedList).mockResolvedValueOnce(renamedList)
    api.renameDocument.mockResolvedValueOnce({ ...plot, name: "Loss.plot.json", changed: [] })
    api.removeDocument.mockResolvedValueOnce([diagram.path])
    const stopWatching = watchDocumentLists()
    const seen: CanvasDocument[] = []
    const initialDoc: CanvasDocument = {
      version: 1, frames: [], strokes: [], texts: [],
      attachments: [
        { id: "plot", kind: "document", path: "project/proj/document/sandbox_plot-toolu_1.plot.json", x: 0, y: 0, width: 720, height: 480 },
        { id: "diagram", kind: "document", path: "project/proj/document/diagram-toolu_2.md", x: 0, y: 500, width: 720, height: 480 },
      ],
    }
    const { container, getByLabelText, queryByLabelText, getByText } = render(<Harness seen={seen} slug="proj" initialDoc={initialDoc} />)

    act(() => { toolbarButton(container, "Add to canvas").click() })
    await act(async () => {})

    fireEvent.click(getByLabelText("Rename sandbox_plot-toolu_1.plot.json"))
    const input = getByLabelText("New name for sandbox_plot-toolu_1.plot.json") as HTMLInputElement
    fireEvent.change(input, { target: { value: "Loss" } })
    fireEvent.blur(input)
    await waitFor(() => expect(api.renameDocument).toHaveBeenLastCalledWith("proj", plot.path, "Loss"))
    // The rename's change to the project's catalog entry reads the list again.
    act(() => {
      for (const listener of changes.listeners) listener({ seq: 1, resource_kind: "document", resource_key: "chat/proj/project.json", version: null, operation: "write", device_id: "this" })
    })
    await waitFor(() => expect(container.textContent).toContain("Loss.plot.json"))
    expect(latest(seen).attachments[0]!.path).toBe(plot.path)

    // Deleting hides the row at once; the request and the attachment removal wait for the undo window.
    fireEvent.click(getByLabelText("Delete diagram-toolu_2.md"))
    expect(queryByLabelText("Delete diagram-toolu_2.md")).toBeNull()
    expect(api.removeDocument).not.toHaveBeenCalled()
    fireEvent.click(getByText("Undo"))
    expect(queryByLabelText("Delete diagram-toolu_2.md")).not.toBeNull()

    vi.useFakeTimers()
    try {
      fireEvent.click(getByLabelText("Delete diagram-toolu_2.md"))
      await act(async () => { vi.advanceTimersByTime(6000) })
    } finally {
      vi.useRealTimers()
      stopWatching()
    }
    expect(api.removeDocument).toHaveBeenCalledWith("proj", diagram.path)
    expect(latest(seen).attachments.map((a) => a.id)).toEqual(["plot"])
    expect(queryByLabelText("Delete diagram-toolu_2.md")).toBeNull()
  })

  it("announces a rename from the add menu that moved the file, so this device's tabs of it follow", async () => {
    const notes = { path: "/work/notes.md", name: "notes.md", mime: "text/markdown" }
    api.listProjectDocuments.mockResolvedValueOnce([notes])
    api.renameDocument.mockResolvedValueOnce({ path: "/work/ideas.md", name: "ideas.md", mime: "text/markdown", changed: ["/work/paper.tex"] })
    const moves: FileMove[] = []
    const changed: string[] = []
    const stopMoves = onFileMove((move) => moves.push(move))
    const stopChanges = onFileChange(() => true, (path) => changed.push(path))
    const { container, getByLabelText } = render(<Harness seen={[]} slug="proj" />)

    act(() => { toolbarButton(container, "Add to canvas").click() })
    await act(async () => {})
    fireEvent.click(getByLabelText("Rename notes.md"))
    const input = getByLabelText("New name for notes.md")
    fireEvent.change(input, { target: { value: "ideas" } })
    fireEvent.blur(input)

    await waitFor(() => expect(moves).toEqual([{ from: notes.path, to: "/work/ideas.md" }]))
    expect(changed).toEqual(["/work/paper.tex"])
    stopMoves()
    stopChanges()
  })

  it("offers the project's stored canvases, none that lies on disk", async () => {
    api.listProjectDocuments.mockResolvedValueOnce([
      { path: "project/proj/document/board.canvas", name: "board.canvas", mime: "application/json" },
      { path: "/home/u/notes/disk.canvas", name: "disk.canvas", mime: "application/json" },
    ])
    const { container } = render(<Harness seen={[]} slug="proj" />)

    act(() => { toolbarButton(container, "Add to canvas").click() })
    await act(async () => {})

    expect(container.textContent).toContain("board.canvas")
    expect(container.textContent).not.toContain("disk.canvas")
  })

  it("lists notes-scoped artifacts when the canvas has no project slug", async () => {
    api.listNotes.mockResolvedValueOnce([
      { path: "note/chart.plot.json", name: "chart.plot.json", mime: "application/json" },
    ])
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} />)

    act(() => { toolbarButton(container, "Add to canvas").click() })
    await act(async () => {})

    expect(container.textContent).toContain("chart.plot.json")
    expect(api.listProjectDocuments).not.toHaveBeenCalledWith(undefined)
  })

  it("shows a readable failure state for malformed or invalid plot documents", async () => {
    api.listProjectDocuments.mockResolvedValueOnce([
      { path: "project/proj/document/broken.plot.json", name: "broken.plot.json", mime: "application/json" },
    ])
    api.loadFileViewerText.mockResolvedValueOnce("null")
    const seen: CanvasDocument[] = []
    const { container } = render(<Harness seen={seen} slug="proj" />)

    act(() => { toolbarButton(container, "Add to canvas").click() })
    await act(async () => {})
    const item = Array.from(container.querySelectorAll("button")).find((b) => b.textContent === "broken.plot.json")
    act(() => { item!.click() })
    await act(async () => {})

    expect(latest(seen).attachments[0]!.kind).toBe("document")
    expect(container.textContent).toContain("Malformed plot document")
  })
})
