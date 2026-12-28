import { useState } from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { ListChecks } from "lucide-react"
import { afterEach, expect, it, vi } from "vitest"
import { FilePanel, FilePanelProvider, FilePanelSlot, FilePanelToggle, PanelLauncher, PinnedPanel, useBarePanel, useOpenFile, useRevealPanelTab } from "../FilePanel"

vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))
vi.mock("@/contexts/TabContext", () => ({ useTabId: () => "tab-1", useTabActive: () => true }))
vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })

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

afterEach(cleanup)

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
vi.mock("../useWorkbenchEditor", () => ({
  useWorkbenchEditor: ({ path }: { path: string }) => ({ content: `editor ${path}`, loadError: null, terminal: null, reveal: () => {} }),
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
  expect(screen.queryByText(/notebook view/)).toBeNull()
  expect(screen.getByText(/editor \/repo\/x\.py/)).toBeInTheDocument()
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
