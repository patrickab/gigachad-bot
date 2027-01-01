// Which half a LaTeX workbench shows, and where the typing goes, after each way to switch.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { FileText } from "lucide-react"
import { beforeEach, expect, it, vi } from "vitest"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { FilePanelProvider, FilePanelSlot, PinnedPanel, useOpenFile, useRevealPanelTab } from "@/features/editor/FilePanel"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import { showingItem, TabContext } from "@/contexts/TabContext"
import type { WorkbenchPane } from "../Workbench"
import type { ChatPlace } from "../WorkbenchChat"

interface EditorCallbacks {
  onClose: () => void
  onSelection: (selection: { path: string; text: string; first: number; last: number }) => void
  onForwardSearch: (path: string, line: number) => void
}
const neovim = vi.hoisted(() => ({ callbacks: null as EditorCallbacks | null, focus: vi.fn(), reveal: vi.fn() }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({ ...await importOriginal<object>(), useNeovimSetting: () => ({ enabled: true }) }))
vi.mock("@/features/editor/NeovimEditor", () => ({ NeovimEditor: () => <p>neovim</p> }))
vi.mock("@/features/editor/useWorkbenchEditor", () => ({
  useWorkbenchEditor: (callbacks: EditorCallbacks) => {
    neovim.callbacks = callbacks
    return { content: "text", loadError: null, terminal: { focus: neovim.focus }, status: { state: "running" }, restart: () => {}, reveal: neovim.reveal, send: () => true, saveUnsaved: async () => {}, saveAll: async () => {} }
  },
}))
// It takes the tab's side panel like the real one
vi.mock("../DocumentChat", async () => {
  const { FilePanel } = await import("@/features/editor/FilePanel")
  return { DocumentChat: ({ onClose }: { onClose: () => void }) => <FilePanel bare label="Chat" onClose={onClose}><p>chat</p></FilePanel> }
})
const saveFile = vi.hoisted(() => vi.fn<() => Promise<boolean>>())
vi.mock("@/features/editor/RootFileView", async () => {
  const { FilePanel } = await import("@/features/editor/FilePanel")
  const RootFileView = ({ path, onClose }: { path: string; onClose: () => void }) => {
    useSavesOnMove(path, saveFile)
    return <FilePanel label="File" onClose={onClose}><p>chapter</p></FilePanel>
  }
  return { RootFileView }
})
vi.mock("../WorkbenchChat", () => ({
  useWorkbenchChat: (_key: string, _lead: unknown, _props: unknown, place: ChatPlace) => ({ quote: place.open, submit: async () => {}, threadId: null }),
}))

const { Workbench } = await import("../Workbench")

const PATH = "/thesis/main.tex"
let pane: WorkbenchPane

function OpenChapter() {
  const openFile = useOpenFile()
  return <button onClick={() => openFile("/thesis/chapter.tex")}>Open chapter</button>
}

function ShowNotes() {
  const revealPanelTab = useRevealPanelTab()
  return <button onClick={() => revealPanelTab("notes", "user")}>Show notes</button>
}

function renderWorkbench() {
  render(
    <TabContext.Provider value={fakeTabContext(showingItem({ kind: "workbench", path: PATH, projectSlug: null }))}>
      <FilePanelProvider><TopBarSlotProvider>
        <ShowNotes />
        <OpenChapter />
        <Workbench
          path={PATH}
          onPathChange={() => {}}
          renderPane={(shown) => { pane = shown; return <p>pages</p> }}
          tools={() => null}
          notices={{ notice: null, report: () => {} }}
          quoteLanguage="latex"
          onForwardSearch={async () => true}
          chatSessionId={undefined}
          onChatSessionChange={() => {}}
          modelProps={{} as never}
        />
        <PinnedPanel id="notes" label="Notes" icon={FileText} place="view"><p>notes</p></PinnedPanel>
        <FilePanelSlot />
      </TopBarSlotProvider></FilePanelProvider>
    </TabContext.Provider>,
  )
}

const shownHalf = () => screen.getByText("neovim").closest(".invisible") === null ? "editor" : "render"
const pressAlt = (key: string) => fireEvent.keyDown(window, { key, altKey: true })

beforeEach(() => { vi.clearAllMocks() })

it("types into Neovim once the user switches to it, and tells the pane when it is out of view", () => {
  renderWorkbench()
  expect([shownHalf(), pane.isShown]).toEqual(["render", true])
  neovim.focus.mockImplementation(() => expect(shownHalf()).toBe("editor"))
  pressAlt("3")
  expect(neovim.focus).toHaveBeenCalledOnce()
  expect([shownHalf(), pane.isShown]).toEqual(["editor", false])
})

it("shows Neovim at a place double-clicked in the PDF, and only moves it for a marked gap", () => {
  renderWorkbench()
  act(() => pane.editor?.reveal(PATH, 7))
  expect(shownHalf()).toBe("render")
  act(() => pane.editor?.reveal(PATH, 12, 3, { focus: true }))
  expect(neovim.reveal).toHaveBeenLastCalledWith(PATH, 12, 3)
  expect(neovim.focus).toHaveBeenCalledOnce()
  expect(shownHalf()).toBe("editor")
})

it.each([
  ["`:q`", () => neovim.callbacks?.onClose()],
  ["a forward search", () => neovim.callbacks?.onForwardSearch(PATH, 4)],
])("shows the PDF after %s", async (_, leaveEditor) => {
  renderWorkbench()
  pressAlt("3")
  await act(async () => leaveEditor())
  expect(shownHalf()).toBe("render")
})

it("opens a closed chat for a quote", () => {
  renderWorkbench()
  pressAlt("1")
  expect(screen.queryByText("chat")).toBeNull()
  act(() => neovim.callbacks?.onSelection({ path: PATH, text: "text", first: 1, last: 1 }))
  expect(screen.getByText("chat")).toBeInTheDocument()
})

it("brings a covered chat to the front with Alt+1 before the key closes it", () => {
  renderWorkbench()
  fireEvent.click(screen.getByRole("button", { name: "Show notes" }))
  pressAlt("1")
  expect(screen.getByText("chat")).toBeInTheDocument()
  pressAlt("1")
  expect(screen.queryByText("chat")).toBeNull()
})

it.each([
  { isStored: true, shown: "chat", gone: "chapter" },
  { isStored: false, shown: "chapter", gone: "chat" },
])("saves a file opened in the chat's place before the chat returns, stored: $isStored", async ({ isStored, shown, gone }) => {
  saveFile.mockResolvedValue(isStored)
  renderWorkbench()
  fireEvent.click(screen.getByRole("button", { name: "Open chapter" }))
  await screen.findByText("chapter")
  expect(screen.queryByText("chat")).toBeNull()
  await act(async () => pressAlt("1"))
  expect(saveFile).toHaveBeenCalledOnce()
  expect(screen.getByText(shown)).toBeInTheDocument()
  expect(screen.queryByText(gone)).toBeNull()
})
