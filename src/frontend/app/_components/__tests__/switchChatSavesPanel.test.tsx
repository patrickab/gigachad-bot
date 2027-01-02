// Opening another chat in a tab ends all the tab shows, also the file in its side panel: unsaved text there is stored first.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { createRef } from "react"
import { beforeEach, expect, it, vi } from "vitest"
import { useOpenFile } from "@/features/editor/FilePanel"
import { saveIfOpen, useSavesOnMove } from "@/features/editor/openDocuments"
import { SidebarProvider } from "@/features/navigation/SidebarContext"
import { TabManager, type TabManagerHandle } from "@/features/navigation/TabManager"

const { branchContext, resourceHooks, settingsContext, undoDeleteContext } = await vi.hoisted(() => import("./tabChatStubs"))
const save = vi.hoisted(() => vi.fn<() => Promise<boolean>>())

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchPiRepositories: async () => [],
  fetchThreads: async () => [],
  fetchHarnesses: async () => [],
  fetchSkills: async () => [],
}))
vi.mock("@/lib/client/streams/changes", () => ({ syncCursorReady: () => Promise.resolve(), subscribeToChanges: () => () => {} }))
vi.mock("@/hooks/useResource", resourceHooks)
vi.mock("@/features/navigation/BranchContext", branchContext)
vi.mock("@/contexts/UndoDeleteContext", undoDeleteContext)
vi.mock("@/contexts/SettingsContext", settingsContext)
vi.mock("../WorkspaceSurface", () => ({
  WorkspaceSurface: function Chat() {
    const openFile = useOpenFile()
    return <button onClick={() => openFile("/repo/main.py")}>open file</button>
  },
}))
vi.mock("@/features/editor/RootFileView", () => ({
  RootFileView: function Editor({ path }: { path: string }) {
    useSavesOnMove(path, save)
    return <output>{path}</output>
  },
}))

const { TabContent } = await import("../TabContent")

const noop = () => {}
const manager = createRef<TabManagerHandle>()
const openChats = () => manager.current!.getTabs().map(({ historyFile }) => historyFile)

beforeEach(() => act(async () => {
  render(<SidebarProvider>
    <TabManager ref={manager} saveUnsavedText={saveIfOpen}><TabContent onOpenChat={noop} onOpenItem={noop} reveal={null as never} /></TabManager>
  </SidebarProvider>)
}))

it.each([
  { isStored: true, expected: ["other.json"] },
  { isStored: false, expected: [null, "other.json"] },
])("another chat replaces the tab only once the panel's file is stored, else it opens beside it: $isStored", async ({ isStored, expected }) => {
  const stored = Promise.withResolvers<boolean>()
  save.mockReturnValue(stored.promise)
  fireEvent.click(screen.getByText("open file"))
  await screen.findByText("/repo/main.py")

  act(() => manager.current!.showChat("other.json"))
  expect(openChats()).toEqual([null])
  await act(async () => stored.resolve(isStored))
  expect(openChats()).toEqual(expected)
})

it("opens another chat at once in a tab without an open editor", () => {
  act(() => manager.current!.showChat("other.json"))
  expect(openChats()).toEqual(["other.json"])
})
