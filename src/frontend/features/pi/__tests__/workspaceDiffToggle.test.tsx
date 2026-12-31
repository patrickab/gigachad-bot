// The key `d` of a thread's workspace in the real file panel: it opens the diff, and pressed again it leaves the panel as it was.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { FileText } from "lucide-react"
import { openWorkspace } from "@/__tests__/threadFixtures"
import { isSidebarBeside, rightPanel, uncoverCenter } from "@/components/ui/center"
import { DEVICE_SETTINGS, readDeviceSetting } from "@/lib/settings/deviceSettings"
import { FilePanelProvider, FilePanelSlot, FilePanelToggle, PinnedPanel, usePanelTabShown } from "@/features/editor/FilePanel"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), readThreadWorkspaceDiff: vi.fn() }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/features/editor/diff/DiffSurface", () => ({ DiffSurface: () => <p>the diff</p> }))
vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: () => false }))

import { useThreadWorkspace } from "../useThreadWorkspace"

const OPEN = openWorkspace({ has_unmerged_work: true })

function Session({ threadId, tabs }: { threadId: string; tabs: string[] }) {
  const { controls, panel } = useThreadWorkspace(threadId)
  const shown = { plan: usePanelTabShown("plan"), notes: usePanelTabShown("notes"), diff: usePanelTabShown("workspace-diff") }
  return <>
    {controls}{panel}<FilePanelToggle />
    {tabs.map((id, order) => <PinnedPanel key={id} id={id} label={id} icon={FileText} place={(["browser", "preview"] as const)[order]}>{id}</PinnedPanel>)}
    <output>{Object.entries(shown).filter(([, isShown]) => isShown).map(([id]) => id).join() || "none"}</output>
  </>
}

async function openSession(threadId: string, tabs: string[]) {
  api.readThreadWorkspace.mockResolvedValue({ workspace: OPEN, preview: null })
  api.readThreadWorkspaceDiff.mockResolvedValue({ base: "abc", diff: "", files: [] })
  render(<FilePanelProvider><main><Session threadId={threadId} tabs={tabs} /></main><FilePanelSlot /></FilePanelProvider>)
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
    expect(screen.queryByText("the diff")).toBeNull()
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
