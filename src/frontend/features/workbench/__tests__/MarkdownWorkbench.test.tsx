// Where a Markdown workbench shows its parts: the chat in the tab, the file as one tab of the right panel.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { openViews } from "@/components/ui/snap-view/openViews"
import { sidebarTakeover } from "@/components/ui/SidebarTakeover"
import { MarkdownWorkbench } from "../MarkdownWorkbench"

vi.mock("@/lib/client", async (original) => ({ ...await original<object>(), onFileMove: () => () => {}, onFileRemoval: () => () => {} }))
vi.mock("@/contexts/ProjectContext", () => ({ useDisplayName: () => () => null }))
// Enabled: Markdown must do without it all the same
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: true, enabled: true, setPreferred: () => {} }) }))
vi.mock("@/contexts/TabContext", async (original) => ({ ...await original<object>(), useTabId: () => "t1", useTabActive: () => true }))
vi.mock("@/contexts/tabWorkingDirectory", async (original) => ({ ...await original<object>(), useTabWorkingDirectory: () => {} }))
vi.mock("@/features/editor/MarkdownEditor", () => ({ MarkdownEditor: ({ path }: { path: string }) => <article>{path}</article> }))
vi.mock("../WorkbenchChat", () => ({ useWorkbenchChat: () => ({}), WorkbenchChat: ({ place }: { place: string }) => <div>chat in the {place}</div> }))

const props = { path: "/p/plan.md", projectSlug: null, onNavigate: () => {} } as unknown as Parameters<typeof MarkdownWorkbench>[0]
const open = () => render(<FilePanelProvider><main><MarkdownWorkbench {...props} /></main><FilePanelSlot /></FilePanelProvider>)
const documentTab = () => screen.getByRole("region", { name: "plan.md" })

beforeEach(() => openViews.set([]))

it("shows the chat in the tab and the file once, at the right", async () => {
  open()
  expect(screen.getByRole("main")).toHaveTextContent("chat in the center")
  await waitFor(() => expect(documentTab()).toContainElement(screen.getByRole("article")))
  expect(screen.getAllByRole("article")).toHaveLength(1)
  expect(sidebarTakeover.get()).toBeNull()
  expect(document.querySelector("[aria-label=Editor]")).toBeNull()
})

it("puts the file away with Alt+2 and brings it back", async () => {
  open()
  const shut = () => screen.queryByRole("button", { name: "Close file panel" }) === null
  await waitFor(() => expect(shut()).toBe(false))
  fireEvent.keyDown(window, { key: "2", altKey: true })
  await waitFor(() => expect(shut()).toBe(true))
  fireEvent.keyDown(window, { key: "2", altKey: true })
  await waitFor(() => expect(shut()).toBe(false))
})
