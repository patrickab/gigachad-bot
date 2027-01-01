// Escape closes a workbench's file or a project's diff, which ends its editor session: unsaved text is stored first, and what cannot be stored stays open.
import { act, render, screen } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { stepOutOfTab } from "@/components/ui/snap-view/content"
import { showingItem, TabContext } from "@/contexts/TabContext"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { SidebarProvider } from "@/features/navigation/SidebarContext"

const PATH = "/work/notes.md"
const { save } = vi.hoisted(() => ({ save: vi.fn<() => Promise<boolean>>() }))
function FakeWorkbench() {
  useSavesOnMove(PATH, save)
  return <p>workbench</p>
}
vi.mock("next/dynamic", () => ({ default: () => FakeWorkbench }))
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
beforeEach(() => { hideItem.mockClear() })

it.each([
  { kind: "workbench" as const, isStored: true },
  { kind: "workbench" as const, isStored: false },
  { kind: "diff" as const, isStored: true },
  { kind: "diff" as const, isStored: false },
])("closes a $kind only once its text is stored: $isStored", async ({ kind, isStored }) => {
  const stored = Promise.withResolvers<boolean>()
  save.mockReturnValue(stored.promise)
  const tab = { ...fakeTabContext(showingItem({ kind, path: PATH, projectSlug: null })), hideItem }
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

  act(() => stepOutOfTab.get()?.())
  expect(hideItem).not.toHaveBeenCalled()
  await act(async () => stored.resolve(isStored))
  expect(hideItem).toHaveBeenCalledTimes(isStored ? 1 : 0)
})
