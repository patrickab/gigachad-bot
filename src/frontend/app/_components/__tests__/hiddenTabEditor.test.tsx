// A tab's document while it is out of sight: a picked file's editor in a background tab, a workbench's controls once its window is closed.
// - The real `TabContent`, `WorkspaceSurface`, file picker and text editor
// - The tab manager is stood in for by a tab context that holds the opened item and `isActive`
import { act, fireEvent, render, screen } from "@testing-library/react"
import { useState } from "react"
import { expect, it, vi } from "vitest"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { showingItem, TabContext, type WorkspaceItem } from "@/contexts/TabContext"
import { closeView, floatOwnView, openViews } from "@/components/ui/snap-view/openViews"
import { SidebarProvider } from "@/features/navigation/SidebarContext"

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  listRootFiles: async () => ({ enabled: true, files: [{ path: "/mnt/notes/notes.txt" }] }),
  loadFileViewerText: async () => "text on disk",
  fetchPiRepositories: async () => [],
  fetchThreads: async () => [],
  fetchHarnesses: async () => [],
  fetchSkills: async () => [],
}))
vi.mock("@/hooks/useResource", async (importOriginal) => {
  const { unreadResources } = await import("@/__tests__/unreadResources")
  return {
    ...unreadResources(await importOriginal<typeof import("@/hooks/useResource")>()),
    useResource: (label: string | null) => label === "Root files" ? true : undefined,
  }
})
vi.mock("@/features/navigation/BranchContext", () => ({ useBranchActions: () => ({ refreshAll: async () => {} }) }))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => ({ schedule: () => {}, pending: () => false }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useHostAccess: () => true,
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: () => null }))
vi.mock("@/features/workbench/LazyWorkbench", () => ({ LazyMarkdownWorkbench: () => null, LazyFileChat: () => null, LazyNotebookWorkbench: () => null }))
vi.mock("@/features/editor/ShellTerminal", () => ({ openAgentTerminal: () => {} }))

vi.stubGlobal("WebSocket", class { static OPEN = 1; readyState = 0; send() {} close() {} })

const { TabContent } = await import("../TabContent")

const noop = () => {}
function Tab({ isActive, shows = null }: { isActive: boolean; shows?: WorkspaceItem | null }) {
  const [item, setItem] = useState(shows)
  const value = fakeTabContext(
    { id: "t1", config: { ...DEFAULT_TAB_CONFIG, selectedModel: "m" }, ...(item && showingItem(item)) },
    { isActive, setWorkspaceItem: setItem },
  )
  return (
    <SidebarProvider>
      <TabContext.Provider value={value}><TabContent onOpenChat={noop} onOpenItem={setItem} reveal={null as never} /></TabContext.Provider>
    </SidebarProvider>
  )
}

it("keeps the text typed into a picked file while its tab is in the back", async () => {
  const { rerender } = render(<Tab isActive />)
  fireEvent.keyDown(window, { key: "o", altKey: true })
  fireEvent.click(await screen.findByText("notes.txt"))
  const editor = await screen.findByDisplayValue("text on disk")
  fireEvent.change(editor, { target: { value: "unsaved work" } })

  await act(async () => rerender(<Tab isActive={false} />))
  await act(async () => rerender(<Tab isActive />))

  expect(screen.getByDisplayValue("unsaved work")).toBeInTheDocument()
})

it.each(["/mnt/notes/a.md", "/mnt/talk/main.tex"])("drops the workbench's controls from the top bar once the window of %s is closed", async (path) => {
  render(<Tab isActive shows={{ kind: "workbench", path, projectSlug: null }} />)
  let view = ""
  await act(async () => { view = floatOwnView("workbench", "t1", { path, projectSlug: null }) })
  expect(screen.getByRole("button", { name: "Open workbench" })).toBeInTheDocument()

  await act(async () => closeView(view))
  expect(screen.queryByRole("button", { name: /Open workbench|Show document/ })).toBeNull()
  act(() => openViews.set([]))
})
