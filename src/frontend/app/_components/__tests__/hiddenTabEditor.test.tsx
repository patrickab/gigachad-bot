// The editor of a file picked in an empty chat, across its tab going to the back and returning.
// - The real `TabContent`, file picker and text editor; the tab's surface is stubbed to nothing
// - The tab manager is stood in for by the tab context's `isActive`
import { act, fireEvent, render, screen } from "@testing-library/react"
import { beforeAll, expect, it, vi } from "vitest"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"

vi.mock("../WorkspaceSurface", () => ({ WorkspaceSurface: () => null }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  listRootFiles: async () => ({ enabled: true, files: [{ path: "/mnt/notes/notes.txt" }] }),
  loadFileViewerText: async () => "text on disk",
  fetchPiRepositories: async () => [],
  fetchThreads: async () => [],
  fetchHarnesses: async () => [],
  fetchSkills: async () => [],
}))
vi.mock("@/hooks/useResource", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/hooks/useResource")>(),
  useResource: (label: string | null) => label === "Root files" ? true : undefined,
  useResourceState: () => ({ value: undefined, error: null }),
  useResourceFamily: () => ({}),
}))
vi.mock("@/features/navigation/BranchContext", () => ({ useBranchActions: () => ({ refreshAll: async () => {} }) }))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => ({ schedule: () => {}, pending: () => false }) }))
vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => ({ enabledTools: [], toggleTool: () => {} }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useHostAccess: () => true,
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: () => null }))
vi.mock("@/features/editor/ShellTerminal", () => ({ openAgentTerminal: () => {} }))

vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
vi.stubGlobal("WebSocket", class { static OPEN = 1; readyState = 0; send() {} close() {} })
beforeAll(() => { Element.prototype.scrollIntoView = () => {} })

const { TabContent } = await import("../TabContent")

const noop = () => {}
function tabContent(isActive: boolean) {
  const value: TabContextValue = {
    tab: {
      id: "t1", chatId: "c1", historyFile: null, title: null,
      config: { ...DEFAULT_TAB_CONFIG, selectedModel: "m" }, projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false,
    },
    isActive,
    setModeLabel: noop, updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: noop, setTitle: noop,
  }
  return <TabContext.Provider value={value}><TabContent onOpenChat={noop} onOpenItem={noop} reveal={null as never} /></TabContext.Provider>
}

it("keeps the text typed into a picked file while its tab is in the back", async () => {
  const { rerender } = render(tabContent(true))
  fireEvent.keyDown(window, { key: "o", altKey: true })
  fireEvent.click(await screen.findByText("notes.txt"))
  const editor = await screen.findByDisplayValue("text on disk")
  fireEvent.change(editor, { target: { value: "unsaved work" } })

  await act(async () => rerender(tabContent(false)))
  await act(async () => rerender(tabContent(true)))

  expect(screen.getByDisplayValue("unsaved work")).toBeInTheDocument()
})
