// Which canvases the tab's top bar offers to share, and under which document key.
// - The canvas and architecture editors are stubbed: only the bar around them is under test
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { scratchItem, showingItem, TabContext, type TabContextValue, type WorkspaceItem } from "@/contexts/TabContext"
import { SidebarProvider } from "@/features/navigation/SidebarContext"

const { readShareAccess } = vi.hoisted(() => ({ readShareAccess: vi.fn() }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  readShareAccess,
}))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useHostAccess: () => false,
}))
vi.mock("@/features/editor/FilePanel", () => ({ FilePanelToggle: () => null }))
vi.mock("@/features/editor/canvas/LazyCanvas", async () => ({
  CanvasCaptureContext: (await import("react")).createContext(null),
  LazyCanvasWorkspace: () => null,
}))
vi.mock("@/features/editor/architecture/LazyArchitectureWindow", () => ({ LazyArchitectureWindow: () => null }))

const { WorkspaceSurface } = await import("../WorkspaceSurface")
const { useCanvasView } = await import("@/features/editor/canvas/useCanvasView")

function CanvasTab() {
  const canvas = useCanvasView()
  return <WorkspaceSurface
    canvas={canvas}
    modelProps={{ models: [] } as never}
    reasoningLevels={undefined}
    reasoningEffort=""
    chat={{} as never}
    chatColumn={null}
    chatBody={null}
    launcher={{ carried: null, onCarriedTaken: () => {}, onFolder: () => {}, onOpenThread: () => {} }}
    launchHarness={null}
  />
}

function tabShowing(item: WorkspaceItem): TabContextValue {
  const unused = () => {}
  return {
    tab: { id: "a", chatId: "chat-a", historyFile: null, title: null, config: DEFAULT_TAB_CONFIG, chatProjectSlug: null, ...showingItem(item) },
    isActive: true,
    setModeLabel: unused, updateConfig: unused, setWorkspaceItem: unused, hideItem: unused, dropItem: unused, setHistoryFile: unused, setTitle: unused,
  }
}

const tabWith = (item: WorkspaceItem) => <SidebarProvider><TabContext.Provider value={tabShowing(item)}><CanvasTab /></TabContext.Provider></SidebarProvider>
const storedCanvas = (path: string): WorkspaceItem => ({ kind: "canvas", path, projectSlug: "p" })

describe("sharing a canvas from the top bar", () => {
  beforeEach(() => {
    readShareAccess.mockReset().mockResolvedValue(null)
  })

  it("offers a stored canvas under its document key", async () => {
    render(tabWith(storedCanvas("p/board.canvas")))
    fireEvent.click(screen.getByRole("button", { name: "Share" }))

    expect(await screen.findByRole("button", { name: "Create link" })).toBeInTheDocument()
    expect(readShareAccess).toHaveBeenCalledWith({ kind: "document", key: "p/board.canvas" })
  })

  it("closes one canvas's panel when the tab shows another canvas", async () => {
    const { rerender } = render(tabWith(storedCanvas("p/board.canvas")))
    fireEvent.click(screen.getByRole("button", { name: "Share" }))
    await screen.findByRole("button", { name: "Create link" })

    rerender(tabWith(storedCanvas("p/other.canvas")))

    expect(screen.queryByRole("dialog", { name: "Share" })).not.toBeInTheDocument()
  })

  it.each<[string, WorkspaceItem]>([
    ["a canvas file of a mounted folder", storedCanvas("/home/user/notes/board.canvas")],
    ["the scratch canvas", scratchItem("p")],
    ["an architecture diagram", { kind: "architecture", path: "graph/p/backend/backend.c4", projectSlug: "p" }],
  ])("offers none for %s", (_name, item) => {
    render(tabWith(item))

    expect(screen.getByRole("button", { name: /Switch to .* theme/ })).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Share" })).not.toBeInTheDocument()
  })
})
