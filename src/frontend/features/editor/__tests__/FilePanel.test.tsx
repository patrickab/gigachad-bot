// The file panel beside a tab's chat: what it shows for an opened file or a launched panel, and collapsing it.
import { useState } from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { ListChecks } from "lucide-react"
import { afterEach, expect, it, vi } from "vitest"
import { centerNeeds } from "@/components/ui/center"
import { SidePanel } from "@/components/ui/SidePanel"
import { DEVICE_SETTINGS, writeDeviceSetting } from "@/lib/settings/deviceSettings"
import { useOutgoing } from "@/hooks/useOutgoing"
import { useSavesOnMove } from "../openDocuments"
import { ApiError, announceFileMove, announceFileRemoval } from "@/lib/client"
import { FilePanel, FilePanelProvider, FilePanelSlot, FilePanelToggle, PanelLauncher, PinnedPanel, useBarePanel, useOpenFile, useRevealPanelTab } from "../FilePanel"

const neovim = vi.hoisted(() => ({ isEnabled: false, saveAll: vi.fn<() => Promise<void>>() }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: neovim.isEnabled, enabled: neovim.isEnabled, setPreferred: () => {} }) }))
vi.mock("@/contexts/TabContext", () => ({ useTabId: () => "tab-1", useTabActive: () => true, useReadTabActive: () => () => true }))

/** While held, every way of a panel lasts until the test ends it, else motion settles at once as in the shared setup. */
const slides = vi.hoisted(() => ({ isHeld: false, underway: [] as { target: number; moveTo: (px: number) => void; end: () => void }[] }))
vi.mock("framer-motion", async (importOriginal) => {
  const original = await importOriginal<typeof import("framer-motion")>()
  original.MotionGlobalConfig.skipAnimations = true
  const hold = (value: { set: (px: number) => void }, target: number, { onComplete }: { onComplete?: () => void }) => {
    const slide = { target, moveTo: (px: number) => value.set(px), end: () => { value.set(target); onComplete?.() } }
    slides.underway.push(slide)
    return { stop: () => { slides.underway = slides.underway.filter((held) => held !== slide) } }
  }
  return {
    ...original,
    useReducedMotion: () => true,
    animate: (...way: Parameters<typeof hold>) => slides.isHeld ? hold(...way) : original.animate(...way as unknown as Parameters<typeof original.animate>),
  }
})

afterEach(() => {
  neovim.isEnabled = false
  slides.isHeld = false
  slides.underway = []
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  localStorage.clear()
})

/** An attachment-like panel owner next to a file link, both in one tab. */
function Tab() {
  const [attachmentOpen, setAttachmentOpen] = useState(true)
  const openFile = useOpenFile()
  return (
    <>
      {attachmentOpen && <FilePanel label="notes.md" onClose={() => setAttachmentOpen(false)}>attachment body</FilePanel>}
      <button onClick={() => openFile("/repo/plot.png")}>open file</button>
      <FilePanelSlot />
    </>
  )
}

it("shows one item at a time: opening a file closes the shown attachment", async () => {
  render(<FilePanelProvider><Tab /></FilePanelProvider>)
  expect(screen.getByText("attachment body")).toBeVisible()

  fireEvent.click(screen.getByRole("button", { name: "open file" }))
  expect(await screen.findByRole("img", { name: "plot.png" })).toBeInTheDocument()
  expect(screen.queryByText("attachment body")).toBeNull()

  fireEvent.click(screen.getByRole("button", { name: "Close panel" }))
  expect(screen.queryByRole("region", { name: "/repo/plot.png" })).toBeNull()
})

it("collapsing keeps the content mounted, so a running Neovim survives", () => {
  render(<FilePanelProvider><Tab /><FilePanelToggle /></FilePanelProvider>)
  fireEvent.click(screen.getByRole("button", { name: "Close file panel" }))
  expect(screen.getByText("attachment body")).toBeInTheDocument()
  fireEvent.click(screen.getByRole("button", { name: "Open file panel" }))
  expect(screen.getByText("attachment body")).toBeVisible()
})

it("opening the shown file again expands a collapsed panel", () => {
  render(<FilePanelProvider><Tab /><FilePanelToggle /></FilePanelProvider>)
  fireEvent.click(screen.getByRole("button", { name: "open file" }))
  fireEvent.click(screen.getByRole("button", { name: "Close file panel" }))
  fireEvent.click(screen.getByRole("button", { name: "open file" }))
  expect(screen.getByRole("button", { name: "Close file panel" })).toBeInTheDocument()
})

vi.mock("@/features/notebook/NotebookDocument", () => ({
  useEditorPath: (path: string) => ({ path, generation: 0 }),
  NotebookDocument: ({ editor }: { editor: { path: string } }) => <div>notebook view {editor.path}</div>,
}))
const FIGURE = vi.hoisted(() => JSON.stringify({ data: [{ y: [1, 2] }], layout: {} }))
vi.mock("@/lib/client", async (original) => ({
  ...await original<object>(),
  syncCursorReady: async () => {},
  loadFileViewerText: async (path: string) => path.endsWith(".canvas") ? JSON.stringify({ version: 1, frames: [], strokes: [], attachments: [], texts: [] }) : FIGURE,
  writeReference: async () => { throw new ApiError("The file was deleted.", 409, "file_gone") },
}))
vi.mock("@/hooks/useFollowFiles", () => ({ useFollowFiles: () => {} }))
vi.mock("@/features/editor/canvas/CanvasEditor", () => ({ CanvasEditor: () => <div>drawn canvas</div> }))
vi.mock("@/components/content/PlotElement", () => ({ PlotElement: () => <div>drawn plot</div> }))
vi.mock("../AssistedConsoleEditor", () => ({
  AssistedConsoleEditor: ({ value, onChange }: { value: string; onChange: (value: string) => void }) => (
    <textarea aria-label="Document text" value={value} onChange={(event) => onChange(event.target.value)} />
  ),
}))
vi.mock("../useWorkbenchEditor", () => ({
  useWorkbenchEditor: ({ path }: { path: string }) => ({ content: path.endsWith(".json") ? FIGURE : `editor ${path}`, loadError: null, terminal: null, status: { state: "running" }, reveal: () => {}, saveAll: neovim.saveAll }),
}))

function OpenButtons() {
  const openFile = useOpenFile()
  return (
    <>
      <button onClick={() => openFile("/repo/x.ipynb")}>open notebook</button>
      <button onClick={() => openFile("/repo/x.py")}>open python</button>
      <FilePanelSlot />
    </>
  )
}

it("opens an .ipynb link in the notebook view and other files in the editor", async () => {
  render(<FilePanelProvider><OpenButtons /></FilePanelProvider>)
  fireEvent.click(screen.getByRole("button", { name: "open notebook" }))
  expect(await screen.findByText("notebook view /repo/x.ipynb")).toBeInTheDocument()

  fireEvent.click(screen.getByRole("button", { name: "open python" }))
  expect(await screen.findByText(/editor \/repo\/x\.py/)).toBeInTheDocument()
  expect(screen.queryByText(/notebook view/)).toBeNull()
})

it.each([
  { file: "/repo/board.canvas", drawn: "drawn canvas" },
  { file: "/repo/sales.plot.json", drawn: "drawn plot" },
  { file: "/repo/figure.json", drawn: "drawn plot" },
])("draws $file instead of showing its JSON", async ({ file, drawn }) => {
  function OpenFile() {
    const openFile = useOpenFile()
    return <><button onClick={() => openFile(file)}>open file</button><FilePanelSlot /></>
  }
  render(<FilePanelProvider><OpenFile /></FilePanelProvider>)
  press("open file")
  expect(await screen.findByText(drawn)).toBeInTheDocument()
})

it("saves the text file's unsaved edits before a canvas takes its place, and stays when it cannot", async () => {
  neovim.isEnabled = true
  neovim.saveAll.mockRejectedValue(new Error("disk full"))
  function OpenFiles() {
    const openFile = useOpenFile()
    return <><button onClick={() => openFile("/repo/x.py")}>open python</button><button onClick={() => openFile("/repo/board.canvas")}>open canvas</button><FilePanelSlot /></>
  }
  render(<FilePanelProvider><OpenFiles /></FilePanelProvider>)
  press("open python")
  await screen.findByRole("region", { name: "/repo/x.py" })
  await act(async () => press("open canvas"))
  expect(screen.getByText("disk full")).toBeInTheDocument()
  expect(screen.getByRole("region", { name: "/repo/x.py" })).toBeInTheDocument()
})

it.each([true, false])("the panel's X closes a file edited in Neovim only once its text is stored: %s", async (isStored) => {
  const saving = Promise.withResolvers<void>()
  neovim.isEnabled = true
  neovim.saveAll.mockReturnValue(saving.promise)
  render(<FilePanelProvider><OpenButtons /></FilePanelProvider>)
  press("open python")
  await screen.findByRole("region", { name: "/repo/x.py" })

  press("Close panel")
  expect(screen.getByRole("region", { name: "/repo/x.py" })).toBeInTheDocument()
  await act(async () => isStored ? saving.resolve() : saving.reject(new Error("disk full")))
  expect(screen.queryByRole("region", { name: "/repo/x.py" }) === null).toBe(isStored)
})

it("follows a rename of the shown file", async () => {
  render(<FilePanelProvider><OpenButtons /></FilePanelProvider>)
  press("open python")
  await screen.findByRole("region", { name: "/repo/x.py" })
  act(() => announceFileMove({ from: "/repo/x.py", to: "/repo/y.py" }))
  expect(screen.getByRole("region", { name: "/repo/y.py" })).toBeInTheDocument()
})

it("closes when the folder of the shown file is deleted", async () => {
  render(<FilePanelProvider><OpenButtons /></FilePanelProvider>)
  press("open python")
  await screen.findByRole("region", { name: "/repo/x.py" })
  act(() => announceFileRemoval("/repo"))
  expect(screen.queryByRole("region", { name: "/repo/x.py" })).toBeNull()
})

it.each([
  { edits: "without edits", isEdited: false },
  { edits: "with unsaved text", isEdited: true },
])("closes a deleted plot unless its text is unsaved: $edits", async ({ isEdited }) => {
  function OpenPlot() {
    const openFile = useOpenFile()
    return <><button onClick={() => openFile("/repo/sales.plot.json")}>open plot</button><FilePanelSlot /></>
  }
  render(<FilePanelProvider><OpenPlot /></FilePanelProvider>)
  press("open plot")
  await screen.findByText("drawn plot")
  press("Text")
  const text = await screen.findByRole("textbox", { name: "Document text" })
  if (isEdited) fireEvent.change(text, { target: { value: "my edit" } })

  await act(async () => announceFileRemoval("/repo/sales.plot.json"))
  const kept = screen.queryByRole("textbox", { name: "Document text" })
  if (isEdited) expect(kept).toHaveValue("my edit")
  else expect(kept).toBeNull()
})

/** A held tab in front, and a chat and a preview that the user or the app opens. */
function HeldTab({ isChatOpenFromStart }: { isChatOpenFromStart: boolean }) {
  const [isChatOpen, setChatOpen] = useBarePanel(isChatOpenFromStart)
  const revealTab = useRevealPanelTab()
  return (
    <>
      {isChatOpen && <FilePanel label="Chat" bare onClose={() => setChatOpen(false)}>chat body</FilePanel>}
      <PinnedPanel id="canvas" label="Canvas" icon={ListChecks} place="view" isHeld revealKey="1">drawing</PinnedPanel>
      <PinnedPanel id="preview" label="Preview" icon={ListChecks} place="preview">the app</PinnedPanel>
      <button onClick={() => setChatOpen(true)}>user opens chat</button>
      <button onClick={() => revealTab("preview", "user")}>user opens preview</button>
      <button onClick={() => revealTab("preview", "app")}>app opens preview</button>
      <FilePanelSlot />
    </>
  )
}
const isInFront = (text: string) => screen.getByText(text).closest(".hidden") === null
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }))

it.each([
  { opening: "app opens preview", isChatOpenFromStart: false, front: "drawing" },
  { opening: "user opens preview", isChatOpenFromStart: false, front: "the app" },
  { opening: null, isChatOpenFromStart: true, front: "drawing" },
  { opening: "user opens chat", isChatOpenFromStart: true, front: "chat body" },
  { opening: "user opens chat", isChatOpenFromStart: false, front: "chat body" },
])("$front is in front of a held tab after: $opening, chat open from the start: $isChatOpenFromStart", ({ opening, isChatOpenFromStart, front }) => {
  render(<FilePanelProvider><HeldTab isChatOpenFromStart={isChatOpenFromStart} /></FilePanelProvider>)
  if (opening) press(opening)
  expect(["drawing", "the app", "chat body"].filter((text) => screen.queryByText(text) && isInFront(text))).toEqual([front])
})

/** A panel launched from the bar, beside a file link. */
function LaunchedTab() {
  const [isOpen, setOpen] = useState(false)
  const openFile = useOpenFile()
  return (
    <>
      <PanelLauncher id="findings" label="Findings" icon={ListChecks} place="view" onOpen={() => setOpen(true)} />
      {isOpen && <PinnedPanel id="findings" label="Findings" icon={ListChecks} place="view" onClose={() => setOpen(false)}>findings body</PinnedPanel>}
      <button onClick={() => openFile("/repo/plot.png")}>open file</button>
      <FilePanelToggle />
      <FilePanelSlot />
    </>
  )
}

it("keeps a launched panel's tab in the empty side panel, and the panel open once it is closed again", () => {
  render(<FilePanelProvider><LaunchedTab /></FilePanelProvider>)
  expect(screen.queryByRole("tab")).toBeNull()

  fireEvent.click(screen.getByRole("button", { name: "Open file panel" }))
  fireEvent.click(screen.getByRole("tab", { name: "Findings" }))
  expect(screen.getByText("findings body")).toBeVisible()
  expect(screen.getAllByRole("tab")).toHaveLength(1)
  expect(screen.getByRole("tab", { name: "Findings" })).toHaveAttribute("aria-selected", "true")

  fireEvent.click(screen.getByRole("button", { name: "Close Findings" }))
  expect(screen.getByRole("tab", { name: "Findings" })).toHaveAttribute("aria-selected", "false")
  fireEvent.click(screen.getByRole("button", { name: "Close file panel" }))
  expect(screen.queryByRole("tab")).toBeNull()
})

it("switches between a launched panel and an opened file", async () => {
  render(<FilePanelProvider><LaunchedTab /></FilePanelProvider>)
  fireEvent.click(screen.getByRole("button", { name: "Open file panel" }))
  fireEvent.click(screen.getByRole("tab", { name: "Findings" }))
  fireEvent.click(screen.getByRole("button", { name: "open file" }))
  expect(await screen.findByRole("tab", { name: "/repo/plot.png" })).toHaveAttribute("aria-selected", "true")
  expect(screen.getByText("findings body")).toBeInTheDocument()

  fireEvent.click(screen.getByRole("tab", { name: "Findings" }))
  expect(screen.getByRole("tab", { name: "Findings" })).toHaveAttribute("aria-selected", "true")
  expect(screen.getByRole("tab", { name: "/repo/plot.png" })).toHaveAttribute("aria-selected", "false")
})

const GUTTER_PX = 20
const CHAT_NEEDS_PX = 323

/** Lays out a row `width` px wide: the panel takes its width and gutter from the main surface, or lies `overlap` px over it while it eases to a slimmer width. */
function layOutRow(width: number) {
  const row = { width, overlap: 0 }
  const observers = new Set<() => void>()
  vi.stubGlobal("ResizeObserver", class {
    constructor(private readonly onResize: () => void) {}
    observe() { observers.add(this.onResize) }
    unobserve() {}
    disconnect() { observers.delete(this.onResize) }
  })
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const panelWidth = parseFloat(document.querySelector("aside")?.style.width ?? "") || 0
    if (this.tagName === "ASIDE") return { width: panelWidth } as DOMRect
    if (this.tagName === "MAIN" && panelWidth > 0) return { width: row.width - panelWidth - GUTTER_PX + row.overlap } as DOMRect
    return { width: row.width } as DOMRect
  })
  const resize = () => act(async () => {
    observers.forEach((onResize) => onResize())
    // The panel takes a new width with the next frame
    await new Promise((resolve) => setTimeout(resolve, 40))
  })
  return { row, resize }
}

it.each([737.25, 737.75])("stays as wide as the chat leaves room for while it eases over the chat, in a row of %d px", async (rowWidth) => {
  const needsBefore = centerNeeds.get()
  centerNeeds.set(CHAT_NEEDS_PX)
  writeDeviceSetting(DEVICE_SETTINGS.filePanelShare, 0.8)
  const { row, resize } = layOutRow(rowWidth)
  render(<FilePanelProvider><div><main /><FilePanelSlot /></div><FilePanel label="notes.md" onClose={() => {}}>note</FilePanel></FilePanelProvider>)
  // Opening takes the panel's width and gutter from the main surface
  for (let opened = 0; opened < 3; opened += 1) await resize()

  const widths: number[] = []
  for (const overlap of [0, 0.9, 0, 0.9, 0]) {
    row.overlap = overlap
    await resize()
    widths.push(parseFloat(document.querySelector("aside")?.style.width ?? ""))
  }
  act(() => centerNeeds.set(needsBefore))

  expect(widths[0]).toBeCloseTo(rowWidth - GUTTER_PX - CHAT_NEEDS_PX, 0)
  expect(new Set(widths).size).toBe(1)
})

it("gives a centered tab the width it ends up with while the left sidebar opens, and the row's width at rest", async () => {
  const WINDOW_PX = 1440
  const SIDEBAR_PX = 280
  const besideSidebarPx = WINDOW_PX - SIDEBAR_PX - GUTTER_PX
  slides.isHeld = true
  const { row, resize } = layOutRow(WINDOW_PX)
  const app = (isOpen: boolean) => (
    <FilePanelProvider>
      <SidePanel side="left" open={isOpen} width={SIDEBAR_PX} movesCenter>files</SidePanel>
      <div><main /><FilePanelSlot /></div>
      {isOpen && <PinnedPanel id="diff" label="Diff" icon={ListChecks} place="result" isCentered revealKey="1">changes</PinnedPanel>}
    </FilePanelProvider>
  )
  const contentWidth = () => screen.getByRole("complementary", { name: "File panel" }).firstElementChild?.getAttribute("style")?.match(/width: ([^;]+)/)?.[1]
  const endSlides = () => act(() => slides.underway.splice(0).forEach(({ end }) => end()))
  const { rerender } = render(app(false))
  endSlides()
  rerender(app(true))
  await resize()
  expect(contentWidth()).toBe(`${besideSidebarPx - 2 * GUTTER_PX}px`)

  for (const easedPx of [SIDEBAR_PX / 2, SIDEBAR_PX - 30]) {
    act(() => slides.underway.find(({ target }) => target === SIDEBAR_PX)?.moveTo(easedPx))
    row.width = WINDOW_PX - easedPx - GUTTER_PX
    await resize()
    expect(contentWidth()).toBe(`${besideSidebarPx - 2 * GUTTER_PX}px`)
  }

  endSlides()
  for (const width of [besideSidebarPx, 1000]) {
    row.width = width
    await resize()
    expect(contentWidth()).toBe(`${width - 2 * GUTTER_PX}px`)
  }
})

/** A document that sends to its chat, in whose place a link of that chat opens a file. */
function SendingTab({ saveFile, onSettled }: { saveFile: () => Promise<boolean>; onSettled: (isSent: boolean) => void }) {
  const [isOpen, setOpen] = useBarePanel(true)
  const openFile = useOpenFile()
  const { outgoing, submit } = useOutgoing({ isOpen, open: () => setOpen(true) })
  useSavesOnMove("/repo/plot.png", saveFile)
  return (
    <>
      {isOpen && <FilePanel label="Chat" bare onClose={() => setOpen(false)}>
        <button onClick={() => outgoing?.take()?.settle(true)}>{outgoing ? "message waits" : "chat is empty"}</button>
      </FilePanel>}
      <button onClick={() => openFile("/repo/plot.png")}>open file</button>
      <button onClick={() => void submit("comments").then(onSettled)}>send</button>
      <FilePanelSlot />
    </>
  )
}

it.each([true, false])("sends to a chat that waits for the file in its place to be saved, or gives the message back, stored: %s", async (isStored) => {
  const saving = Promise.withResolvers<boolean>()
  const onSettled = vi.fn()
  render(<FilePanelProvider><SendingTab saveFile={() => saving.promise} onSettled={onSettled} /></FilePanelProvider>)
  press("open file")
  await screen.findByRole("img", { name: "plot.png" })
  await act(async () => press("send"))
  expect(onSettled).not.toHaveBeenCalled()
  await act(async () => saving.resolve(isStored))
  if (isStored) await act(async () => press("message waits"))
  else expect(screen.getByRole("img", { name: "plot.png" })).toBeInTheDocument()
  expect(onSettled).toHaveBeenCalledExactlyOnceWith(isStored)
})
