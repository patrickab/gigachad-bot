// The key `d` of a thread's workspace in the real file panel: it opens the diff, and pressed again it leaves the panel as it was.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { useEffect } from "react"
import { Eye, FileText } from "lucide-react"
import { openWorkspace } from "@/__tests__/threadFixtures"
import { isSidebarBeside, rightPanel, uncoverCenter } from "@/components/ui/center"
import { SIDE_CARD_INSET_PX } from "@/components/ui/SidePanel"
import { DEVICE_SETTINGS, readDeviceSetting } from "@/lib/settings/deviceSettings"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { FilePanelProvider, FilePanelSlot, FilePanelToggle, PanelLauncher, PinnedPanel, usePanelTabShown, useRevealPanelTab } from "@/features/editor/FilePanel"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), readThreadWorkspaceDiff: vi.fn() }))
const saveEditedFile = vi.hoisted(() => vi.fn<() => Promise<boolean>>())

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/features/editor/diff/DiffSurface", () => ({ DiffSurface: () => <p>the diff</p> }))
// A checkout's diff with a file open in the editor
vi.mock("@/features/editor/diff/DiffViewer", () => ({
  DiffViewer: function EditedDiff({ id, onEditingChange }: { id: string; onEditingChange: (isEditing: boolean) => void }) {
    useSavesOnMove(id, saveEditedFile)
    useEffect(() => onEditingChange(true), []) // eslint-disable-line react-hooks/exhaustive-deps
    return <p>the edited file</p>
  },
}))
vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: () => false }))

import { useThreadWorkspace } from "../useThreadWorkspace"

const OPEN = openWorkspace({ has_unmerged_work: true })

/** A view that is asked to the front before it is there, as one that loads lazily. */
function LoadingView() {
  const reveal = useRevealPanelTab()
  return <button type="button" onClick={() => reveal("loading", "user")}>Open loading view</button>
}

function Session({ threadId, tabs, hasLauncher }: { threadId: string; tabs: string[]; hasLauncher: boolean }) {
  const { controls, panel } = useThreadWorkspace(threadId)
  const shown = { plan: usePanelTabShown("plan"), notes: usePanelTabShown("notes"), diff: usePanelTabShown("workspace-diff") }
  return <>
    {controls}{panel}<FilePanelToggle /><LoadingView />
    {hasLauncher && <PanelLauncher id="launched" label="Launched" icon={Eye} place="preview" onOpen={() => {}} />}
    {tabs.map((id, order) => <PinnedPanel key={id} id={id} label={id} icon={FileText} place={(["browser", "preview"] as const)[order]}>{id}</PinnedPanel>)}
    <output>{Object.entries(shown).filter(([, isShown]) => isShown).map(([id]) => id).join() || "none"}</output>
  </>
}

async function openSession(threadId: string, tabs: string[], hasLauncher = false, workspace = OPEN) {
  api.readThreadWorkspace.mockResolvedValue({ workspace, preview: null })
  api.readThreadWorkspaceDiff.mockResolvedValue({ base: "abc", diff: "", files: [] })
  render(<FilePanelProvider><main><Session threadId={threadId} tabs={tabs} hasLauncher={hasLauncher} /></main><FilePanelSlot /></FilePanelProvider>)
  await screen.findByRole("button", { name: /^Workspace ws\/session/ })
}

const shownTab = () => screen.getByRole("status").textContent
const pressDiffKey = () => fireEvent.keyDown(document.body, { key: "d" })

afterEach(() => { vi.clearAllMocks() })

describe("the diff's key", () => {
  it("leaves an empty panel closed again", async () => {
    await openSession("empty", [])
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("diff"))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("none"))
    await waitFor(() => expect(screen.queryByText("the diff")).toBeNull())
  })

  it("brings back the tab that was in front", async () => {
    await openSession("tabs", ["plan", "notes"])
    fireEvent.click(screen.getByRole("tab", { name: /notes/ }))
    expect(shownTab()).toBe("notes")
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("diff"))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("notes"))
  })

  it("collapses a panel that was collapsed", async () => {
    await openSession("collapsed", ["plan"])
    fireEvent.click(screen.getAllByRole("button", { name: /file panel/i })[0])
    await waitFor(() => expect(shownTab()).toBe("none"))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("diff"))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("none"))
  })

  it("brings a diff behind another tab to the front instead of closing it", async () => {
    await openSession("behind", ["plan"])
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("diff"))
    fireEvent.click(screen.getByRole("tab", { name: /plan/ }))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("diff"))
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("plan"))
  })
})

describe("the diff's key while a file is edited in it", () => {
  async function openEditedDiff(threadId: string) {
    await openSession(threadId, [], false, { ...OPEN, state: "landed" })
    pressDiffKey()
    await screen.findByText("the edited file")
  }

  it("saves the file and closes", async () => {
    saveEditedFile.mockResolvedValue(true)
    await openEditedDiff("edit-saved")
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("none"))
    expect(saveEditedFile).toHaveBeenCalledOnce()
  })

  it("stays open when the file cannot be saved", async () => {
    saveEditedFile.mockResolvedValue(false)
    await openEditedDiff("edit-unsaved")
    await act(async () => { pressDiffKey() })
    expect(saveEditedFile).toHaveBeenCalledOnce()
    expect(shownTab()).toBe("diff")
  })
})

describe("the chat", () => {
  const isChatCovered = () => rightPanel.get()?.isCovering

  it("gives its place to the diff and has it back once the diff is closed", async () => {
    await openSession("covered", ["plan"])
    expect(isChatCovered()).toBe(false)
    pressDiffKey()
    await waitFor(() => expect(isChatCovered()).toBe(true))
    pressDiffKey()
    await waitFor(() => expect(isChatCovered()).toBe(false))
  })

  it("comes back beside the diff when asked for, until the diff is opened anew", async () => {
    await openSession("uncovered", ["plan"])
    pressDiffKey()
    await waitFor(() => expect(isChatCovered()).toBe(true))
    act(() => { uncoverCenter() })
    expect(isChatCovered()).toBe(false)
    expect(shownTab()).toBe("diff")
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("plan"))
    pressDiffKey()
    await waitFor(() => expect(isChatCovered()).toBe(true))
  })

  it("takes the bars of the diff along only while it is covered beside the left sidebar", async () => {
    const isBarless = () => rightPanel.get()?.isBarless
    await openSession("bars", ["plan"])
    pressDiffKey()
    await waitFor(() => expect(isChatCovered()).toBe(true))
    expect(isBarless()).toBe(false)
    act(() => { isSidebarBeside.set(true) })
    expect(isBarless()).toBe(true)
    act(() => { uncoverCenter() })
    expect(isBarless()).toBe(false)
    act(() => { isSidebarBeside.set(false) })
  })

  it("stays covered on a return to the tab, until the user pulls the diff off", async () => {
    await openSession("returned", ["plan"])
    pressDiffKey()
    await waitFor(() => expect(isChatCovered()).toBe(true))
    act(() => { uncoverCenter({ isCenteredKept: true }) })
    expect(isChatCovered()).toBe(true)
    act(() => { uncoverCenter() })
    expect(isChatCovered()).toBe(false)
  })
})

describe("the panel a closed diff shuts", () => {
  const panel = () => screen.getByLabelText("File panel")
  const isOverChat = () => panel().classList.contains("absolute")

  async function openDiffAlone(threadId: string) {
    await openSession(threadId, [])
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("diff"))
    await screen.findByText("the diff")
  }

  it("slides away over the chat with the diff in it, which goes once it is shut", async () => {
    await openDiffAlone("sliding")
    pressDiffKey()
    expect(shownTab()).toBe("none")
    expect(panel()).toHaveTextContent("the diff")
    expect(screen.queryByText("Nothing open")).toBeNull()
    expect(isOverChat()).toBe(true)
    await waitFor(() => expect(screen.queryByText("the diff")).toBeNull())
    expect(isOverChat()).toBe(false)
  })

  it("keeps the bars of both sides hidden until it is shut", async () => {
    act(() => { isSidebarBeside.set(true) })
    await openDiffAlone("barless")
    expect(rightPanel.get()?.isBarless).toBe(true)
    pressDiffKey()
    expect(rightPanel.get()?.isBarless).toBe(true)
    await waitFor(() => expect(rightPanel.get()?.isBarless).toBe(false))
    act(() => { isSidebarBeside.set(false) })
  })

  it("keeps a diff opened again on the way", async () => {
    await openDiffAlone("reopened")
    pressDiffKey()
    pressDiffKey()
    expect(shownTab()).toBe("diff")
    await act(() => new Promise((resolve) => setTimeout(resolve, 500)))
    expect(panel()).toHaveTextContent("the diff")
  })

  it("stays open when the user had opened it empty", async () => {
    await openSession("opened-empty", [], true)
    fireEvent.click(screen.getByRole("button", { name: "Open file panel" }))
    expect(screen.getByText("Nothing open")).toBeVisible()
    pressDiffKey()
    await screen.findByText("the diff")
    pressDiffKey()
    expect(screen.queryByText("the diff")).toBeNull()
    expect(screen.getByText("Nothing open")).toBeVisible()
    expect(screen.getAllByRole("button", { name: "Close file panel" })).not.toHaveLength(0)
  })

  it.each([{ name: "alone", tabs: [] }, { name: "over a collapsed tab", tabs: ["plan"] }])("drops a diff $name when a view still loading opens the panel on the way", async ({ name, tabs }) => {
    await openSession(`overtaken ${name}`, tabs)
    if (tabs.length > 0) fireEvent.click(screen.getAllByRole("button", { name: /file panel/i })[0])
    pressDiffKey()
    await screen.findByText("the diff")
    pressDiffKey()
    fireEvent.click(screen.getByRole("button", { name: "Open loading view" }))
    expect(screen.queryByText("the diff")).toBeNull()
    // The panel stays open for what was asked: the tab beneath shows until that is there
    expect(shownTab()).toBe(tabs[0] ?? "none")
  })

  it("no longer lies over the chat once the diff is pulled off", async () => {
    await openDiffAlone("pulled-off")
    expect(isOverChat()).toBe(true)
    act(() => { uncoverCenter() })
    expect(isOverChat()).toBe(false)
  })
})

describe("the edge of the diff over the chat", () => {
  const WINDOW_PX = 1400
  const edge = () => screen.getByRole("separator", { name: "Resize sidebar" })
  const pointer = (type: string, clientX: number) => fireEvent(edge(), new MouseEvent(type, { bubbles: true, button: 0, clientX }))

  async function openCoveringDiff(threadId: string) {
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, WINDOW_PX, 800))
    HTMLElement.prototype.setPointerCapture = vi.fn()
    await openSession(threadId, ["plan"])
    pressDiffKey()
    const panel = screen.getByRole("complementary", { name: "File panel" })
    await waitFor(() => expect(parseFloat(panel.style.width)).toBeGreaterThan(WINDOW_PX - 100))
  }

  afterEach(() => { vi.restoreAllMocks() })

  it("keeps the usual gap to a left sidebar beside it", async () => {
    act(() => { isSidebarBeside.set(true) })
    await openCoveringDiff("gap")
    const panel = screen.getByRole("complementary", { name: "File panel" })
    await waitFor(() => expect(parseFloat(panel.style.width)).toBe(WINDOW_PX - 2 * SIDE_CARD_INSET_PX.side))
    act(() => { isSidebarBeside.set(false) })
  })

  it("leaves the tab beneath beside the chat when only pressed", async () => {
    await openCoveringDiff("pressed")
    pointer("pointerdown", 0)
    pointer("pointerup", 0)
    expect(rightPanel.get()?.isCovering).toBe(true)
    pressDiffKey()
    await waitFor(() => expect(shownTab()).toBe("plan"))
    expect(rightPanel.get()?.isCovering).toBe(false)
  })

  it("brings the chat back when pulled, and keeps the panel's stored width", async () => {
    await openCoveringDiff("pulled")
    const shareBefore = readDeviceSetting(DEVICE_SETTINGS.filePanelShare)
    pointer("pointerdown", 0)
    pointer("pointermove", 300)
    expect(rightPanel.get()?.isCovering).toBe(false)
    expect(shownTab()).toBe("diff")
    expect(readDeviceSetting(DEVICE_SETTINGS.filePanelShare)).toBe(shareBefore)
  })
})
