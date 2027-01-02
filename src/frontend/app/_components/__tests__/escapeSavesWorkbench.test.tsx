// Escape or a close button closes a workbench, a project's diff or a plain document, and a link in a document leads elsewhere, each of which ends its editor session: unsaved text is stored first, and what cannot be stored stays open.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { stepOutOfTab } from "@/components/ui/snap-view/content"
import { showingItem, TabContext, type WorkspaceItem } from "@/contexts/TabContext"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { SidebarProvider } from "@/features/navigation/SidebarContext"

const PATH = "/work/notes.md"
const { save, shown } = vi.hoisted(() => ({ save: vi.fn<() => Promise<boolean>>(), shown: { path: "" } }))
function FakeWorkbench({ onNavigate, onClose }: { onNavigate?: (path: string) => void; onClose?: () => void }) {
  useSavesOnMove(shown.path, save)
  return <>
    <p>workbench</p>
    <button onClick={() => onNavigate?.("/work/other.md")}>follow link</button>
    <button onClick={onClose}>close editor</button>
  </>
}
vi.mock("next/dynamic", () => ({ default: () => FakeWorkbench }))
vi.mock("@/features/editor/LazyDocumentEditor", () => ({ LazyDocumentEditor: FakeWorkbench }))
vi.mock("@/features/settings/ModelDropdown", () => ({ ModelDropdown: () => null }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useHostAccess: () => true,
}))
vi.mock("@/features/editor/FilePanel", () => ({ FilePanelToggle: () => null, useBarePanel: () => [false, () => {}] }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  prepareWorkbench: async (path: string) => ({ path }),
}))

const { WorkspaceSurface } = await import("../WorkspaceSurface")

const hideItem = vi.fn()
const setWorkspaceItem = vi.fn()
beforeEach(() => {
  hideItem.mockClear()
  setWorkspaceItem.mockClear()
})

async function openSurface(kind: WorkspaceItem["kind"], path = PATH) {
  shown.path = path
  const tab = { ...fakeTabContext(showingItem({ kind, path, projectSlug: null })), hideItem, setWorkspaceItem }
  render(<SidebarProvider><TabContext.Provider value={tab}>
    <WorkspaceSurface
      modelProps={{ models: [] } as never}
      reasoningLevels={undefined}
      reasoningEffort=""
      chat={{} as never}
      chatBody={null}
      launcher={{ carried: null, onCarriedTaken: () => {}, onFolder: () => {}, onOpenThread: () => {} }}
      launchHarness={null}
    />
  </TabContext.Provider></SidebarProvider>)
  await screen.findByText("workbench")
}

it.each([
  { kind: "workbench" as const, isStored: true },
  { kind: "workbench" as const, isStored: false },
  { kind: "diff" as const, isStored: true },
  { kind: "diff" as const, isStored: false },
])("closes a $kind only once its text is stored: $isStored", async ({ kind, isStored }) => {
  const stored = Promise.withResolvers<boolean>()
  save.mockReturnValue(stored.promise)
  await openSurface(kind)

  act(() => stepOutOfTab.get()?.())
  expect(hideItem).not.toHaveBeenCalled()
  await act(async () => stored.resolve(isStored))
  expect(hideItem).toHaveBeenCalledTimes(isStored ? 1 : 0)
})

it.each([true, false])("a link in a document leads elsewhere only once its text is stored: %s", async (isStored) => {
  save.mockResolvedValue(isStored)
  await openSurface("document")
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "follow link" })) })
  expect(setWorkspaceItem).toHaveBeenCalledTimes(isStored ? 1 : 0)
})

const CLOSE_BUTTONS = [
  { view: "document", kind: "document" as const, path: PATH, button: "Close file" },
  { view: "Markdown workbench", kind: "workbench" as const, path: PATH, button: "Close file" },
  { view: "LaTeX workbench", kind: "workbench" as const, path: "/work/talk.tex", button: "Close file" },
  { view: "notebook", kind: "document" as const, path: "/work/analysis.ipynb", button: "Close file" },
  // The diff's editor stands in for its `Close diff` button, which calls the same `onClose`
  { view: "diff", kind: "diff" as const, path: "/work", button: "close editor" },
]

it.each(CLOSE_BUTTONS.flatMap((close) => [{ ...close, isStored: true }, { ...close, isStored: false }]))(
  "the close button of a $view closes it only once its text is stored: $isStored",
  async ({ kind, path, button, isStored }) => {
    save.mockResolvedValue(isStored)
    await openSurface(kind, path)
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: button })) })
    expect(hideItem).toHaveBeenCalledTimes(isStored ? 1 : 0)
  },
)
