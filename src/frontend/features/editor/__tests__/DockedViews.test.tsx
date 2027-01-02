// Views docked in a tab's file panel or the left sidebar: which one is in front, how it floats and closes.
import { act, fireEvent, render, renderHook, screen } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { ListChecks } from "lucide-react"
import { FilePanel, FilePanelProvider, FilePanelSlot, FilePanelToggle, PinnedPanel, useBarePanel, useOpenFile, usePanelTabShown } from "@/features/editor/FilePanel"
import { frontTab, useIsContentShown } from "@/components/ui/snap-view/content"
import { openSnapView } from "@/components/ui/snap-view/defineSnapView"
import { dockView, floatView, openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { SidebarView, useSidebarView } from "@/components/ui/snap-view/SidebarView"
import { OpenItemProvider, SnapContentLayer } from "@/components/ui/snap-view/SnapContent"
import { DockedViews } from "../DockedViews"
import { useSavesOnMove } from "../openDocuments"
import { canvasView, documentView } from "../snapViews"

vi.mock("@/lib/client", async (original) => ({ ...await original<object>(), onFileMove: () => () => {}, onFileRemoval: () => () => {} }))
vi.mock("@/contexts/ProjectContext", () => ({ useDisplayName: () => () => null }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))
vi.mock("@/contexts/TabContext", async (original) => ({ ...await original<object>(), useTabId: () => "t1" }))
vi.mock("../canvas/LazyCanvas", () => ({ LazyCompanionCanvas: ({ path }: { path: string }) => {
  if (path.includes("broken")) throw new Error("The canvas broke")
  return <div>drawing {path}</div>
} }))

const saveDocument = vi.fn<() => Promise<boolean>>()
vi.mock("../LazyDocumentEditor", () => ({ LazyDocumentEditor: function Editor({ path }: { path: string }) {
  useSavesOnMove(path, saveDocument)
  return <div>editing {path}</div>
} }))

const PATH = "note/ideas.canvas"
const dock = (path = PATH) => act(() => dockView(openSnapView(canvasView, { path, projectSlug: null }), "t1"))
/** jsdom applies no stylesheet: the `hidden` class is what hides. */
const isShown = (element: HTMLElement) => element.closest(".hidden") === null
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }))

/** A tab with a chat drawer like a workbench's, its reopen button in the top bar. */
function Tab({ chat = false, pinned = false }: { chat?: boolean; pinned?: boolean }) {
  const [isChatOpen, setChatOpen] = useBarePanel(chat)
  const openFile = useOpenFile()
  const isPinnedShown = usePanelTabShown("tasks")
  return <>
    {isChatOpen ? <FilePanel label="Chat" bare actions={<span>model</span>} onClose={() => setChatOpen(false)}>chat body</FilePanel>
      : <button onClick={() => setChatOpen(true)}>Open chat</button>}
    {pinned && <PinnedPanel id="tasks" label="Tasks" icon={ListChecks} place="preview">{isPinnedShown ? "tasks load" : "tasks rest"}</PinnedPanel>}
    <button onClick={() => openFile("/repo/plot.png")}>open file</button>
    <FilePanelToggle />
  </>
}
const show = (props = {}) => render(<FilePanelProvider><Tab {...props} /><SnapContentLayer /><DockedViews /><FilePanelSlot /></FilePanelProvider>)
const dockedIn = () => openViews.get().map((canvas) => canvas.dockedIn)

beforeEach(() => openViews.set([]))

const drawing = (path = PATH) => screen.getByText(`drawing ${path}`)
const pick = (name: string) => fireEvent.click(screen.getByRole("tab", { name }))

it("is a tab beside an open chat, one click apart, and the chat keeps its own header once it is gone", () => {
  show({ chat: true })
  dock()
  expect(isShown(drawing())).toBe(true)
  expect(isShown(screen.getByText("chat body"))).toBe(false)
  expect(screen.queryByText("model")).toBeNull()
  pick("Chat")
  expect(screen.getByText("model")).toBeInTheDocument()
  expect(isShown(screen.getByText("chat body"))).toBe(true)
  expect(isShown(drawing())).toBe(false)
  pick("ideas")
  expect(isShown(drawing())).toBe(true)

  press("Close ideas")
  expect(openViews.get()).toEqual([])
  expect(isShown(screen.getByText("chat body"))).toBe(true)
  expect(screen.getByRole("button", { name: "Close chat" })).toBeInTheDocument()
})

it.each([
  { outcome: "stays when its save is refused", isSaved: false, docked: ["t1"] },
  { outcome: "closes once its save went through", isSaved: true, docked: [] },
])("a docked document with unsaved text $outcome", async ({ isSaved, docked }) => {
  saveDocument.mockResolvedValue(isSaved)
  show()
  act(() => dockView(openSnapView(documentView, { path: "note/todo.md", projectSlug: null }), "t1"))
  await act(async () => press("Close todo.md"))
  expect(dockedIn()).toEqual(docked)
})

it("floats by its button, offered only while its tab shows", () => {
  show({ chat: true })
  dock()
  pick("Chat")
  expect(screen.queryByRole("button", { name: "Float canvas" })).toBeNull()
  pick("ideas")
  press("Float canvas")
  expect(dockedIn()).toEqual([null])
})

it("stays a tab while the user opens the chat or a file, which come to the front", async () => {
  show()
  dock()
  press("Open chat")
  expect(isShown(screen.getByText("chat body"))).toBe(true)
  pick("ideas")
  press("open file")
  expect(isShown(await screen.findByRole("img", { name: "plot.png" }))).toBe(true)
  expect(dockedIn()).toEqual(["t1"])
})

it("keeps the front when the chat opens by itself after a reload", () => {
  dock()
  const { rerender } = render(<FilePanelProvider><SnapContentLayer /><DockedViews /><FilePanelSlot /></FilePanelProvider>)
  rerender(<FilePanelProvider><SnapContentLayer /><DockedViews /><FilePanelSlot /><Tab chat /></FilePanelProvider>)
  expect(isShown(drawing())).toBe(true)
  pick("Chat")
  expect(isShown(screen.getByText("chat body"))).toBe(true)
})

it("keeps the front when a panel opens by itself, e.g. a preview the agent starts, until it is closed or put away", () => {
  const view = (revealKey: string | null) => <FilePanelProvider><SnapContentLayer /><DockedViews /><FilePanelSlot />{revealKey && <PinnedPanel id="preview" label="Preview" icon={ListChecks} place="preview" revealKey={revealKey}>the app</PinnedPanel>}</FilePanelProvider>
  const { rerender } = render(view(null))
  dock()
  rerender(view("1"))
  expect(isShown(drawing())).toBe(true)
  press("Close file panel")
  rerender(view("2"))
  expect(isShown(screen.getByText("the app"))).toBe(true)

  pick("ideas")
  press("Close ideas")
  dock("note/second.canvas")
  press("Close second")
  rerender(view("3"))
  expect(isShown(screen.getByText("the app"))).toBe(true)
})

it("a press in the drawing keeps it in front, also where it only showed for lack of anything else", () => {
  const view = (isRunning: boolean) => <FilePanelProvider><SnapContentLayer /><DockedViews /><FilePanelSlot /><FilePanelToggle />{isRunning && <PinnedPanel id="preview" label="Preview" icon={ListChecks} place="preview" revealKey="1">the app</PinnedPanel>}</FilePanelProvider>
  const { rerender } = render(view(false))
  dock()
  press("Close file panel")
  press("Open file panel")
  fireEvent.pointerDown(drawing())
  rerender(view(true))
  expect(isShown(drawing())).toBe(true)
})

it("several canvases dock side by side and rest the tab behind them", () => {
  show({ pinned: true })
  dock()
  dock("note/second.canvas")
  expect(isShown(drawing("note/second.canvas"))).toBe(true)
  expect(screen.getByText("tasks rest")).toBeInTheDocument()
  pick("ideas")
  expect(isShown(drawing())).toBe(true)
})

it("a docked canvas that breaks shows its error and can still be closed", () => {
  vi.spyOn(console, "error").mockImplementation(() => {})
  show()
  dock("note/broken.canvas")
  expect(screen.getByRole("alert")).toHaveTextContent("The canvas broke")
  press("Close broken")
  expect(openViews.get()).toEqual([])
})

it("fills the left sidebar without a bar, one at a time", () => {
  const onOpenItem = vi.fn()
  function Side() {
    const view = useSidebarView()
    return view ? <SidebarView view={view} onCollapse={() => {}} /> : <>navigation</>
  }
  render(<OpenItemProvider value={onOpenItem}><SnapContentLayer /><Side /></OpenItemProvider>)
  for (const path of [PATH, "note/second.canvas"]) act(() => dockView(openSnapView(canvasView, { path, projectSlug: null }), SIDEBAR_DOCK))
  expect(drawing("note/second.canvas")).toBeInTheDocument()
  expect(dockedIn()).toEqual([null, SIDEBAR_DOCK])
  expect(screen.queryByRole("button", { name: "Close sidebar" })).toBeNull()
  press("Show canvas large")
  expect(onOpenItem).toHaveBeenCalledWith({ kind: "canvas", path: "note/second.canvas", projectSlug: null })
  expect(screen.getByText("navigation")).toBeInTheDocument()
})

it("tells its content that it cannot be seen behind another panel tab or in a closed panel", () => {
  show({ chat: true })
  dock()
  act(() => frontTab.set("t1"))
  const [{ id }] = openViews.get()
  const { result } = renderHook(() => useIsContentShown(id))
  expect(result.current).toBe(true)
  pick("Chat")
  expect(result.current).toBe(false)
  pick("ideas")
  expect(result.current).toBe(true)
  press("Close file panel")
  expect(result.current).toBe(false)
  act(() => floatView(id))
  expect(result.current).toBe(true)
  act(() => frontTab.set(null))
})
