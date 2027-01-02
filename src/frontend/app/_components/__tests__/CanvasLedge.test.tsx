// The ledge of a large canvas: it goes into the left sidebar beside the chat or session it was last called from.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { createRef } from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { TabManager, type TabManagerHandle } from "@/features/navigation/TabManager"
import { frontTab } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { closeView, dockView, openView, openViews, PUT_AWAY, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { enterMode, showInSidebar } from "@/components/ui/snap-view/sidebarTools"
import { shownItem, useTab, type Tab, type WorkspaceItem } from "@/contexts/TabContext"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { CanvasLedge } from "../CanvasLedge"

vi.mock("@/lib/client", async (original) => ({ ...await original<object>(), onFileMove: () => () => {}, onFileRemoval: () => () => {} }))
vi.mock("@/contexts/ProjectContext", () => ({ useDisplayName: () => () => null }))

// jsdom has no PointerEvent: without it a drag never sees its button and place
vi.stubGlobal("PointerEvent", class extends MouseEvent {})

const canvas = (path = "note/ideas.canvas"): WorkspaceItem => ({ kind: "canvas", path, projectSlug: null })
const session = (threadId: string): WorkspaceItem => ({ kind: "pi", path: "/repo", projectSlug: null, pi: { threadId } as WorkspaceItem["pi"] })

const view = { icon: () => null, useTitle: () => "", render: () => null }
const tool = defineSnapView({ ...view, kind: "test-tool", noun: "tool", sidebarTool: {} } as never)
const other = defineSnapView({ ...view, kind: "test-document", noun: "document" } as never)

function Content() {
  const { tab, isActive } = useTab()
  const shown = shownItem(tab)
  return isActive && shown?.kind === "canvas" ? <CanvasLedge path={shown.path} projectSlug={null} /> : null
}

let front: Tab
const handle = createRef<TabManagerHandle>()
const show = (item: WorkspaceItem) => act(() => handle.current!.showItem(item))
const ledge = () => screen.getByRole("button", { name: "Move canvas to sidebar" })
const drag = (...xs: number[]) => {
  const grip = ledge()
  fireEvent.pointerDown(grip, { button: 0, pointerId: 1, clientX: 600, clientY: 5 })
  for (const clientX of xs) fireEvent.pointerMove(grip, { pointerId: 1, clientX, clientY: 20 })
  fireEvent.pointerUp(grip, { pointerId: 1 })
}
const inSidebar = () => openViews.get().filter((view) => view.dockedIn === SIDEBAR_DOCK).map((view) => view.path)

beforeEach(() => {
  HTMLElement.prototype.setPointerCapture = () => {}
  openViews.set([])
  render(<TabManager ref={handle} onActiveTabChange={(tab) => { front = tab; frontTab.set(tab.id) }}><Content /></TabManager>)
})

it("leaves a chat in its tab", () => {
  const chat = front.id
  show(canvas())
  fireEvent.click(ledge())
  expect(front).toMatchObject({ id: chat, workspaceItem: null })
  expect(inSidebar()).toEqual(["note/ideas.canvas"])
})

it("never replaces a session and goes beside the one it was called from last", () => {
  show(session("first"))
  show(canvas())
  act(() => handle.current!.openTab({ ...front, id: "second", workspaceItem: session("second"), openedFrom: undefined }))
  show(canvas())
  fireEvent.click(ledge())
  expect(front.id).toBe("second")
  expect(handle.current!.getTabs().map((tab) => tab.workspaceItem?.pi?.threadId)).toEqual(["first", "second"])
})

it.each<[string, WorkspaceItem]>([
  ["a LaTeX workbench", { kind: "workbench", path: "/repo/main.tex", projectSlug: null }],
  ["a session that has not started", { kind: "pi", path: "/repo", projectSlug: null }],
])("leaves %s as it was", (_name, item) => {
  show(item)
  show(canvas())
  fireEvent.click(ledge())
  expect(front.workspaceItem).toMatchObject(item)
  expect(handle.current!.getTabs()).toHaveLength(1)
})

it("lies over the mode of the session it goes beside", () => {
  show(session("first"))
  act(() => enterMode(tool))
  show(canvas())
  fireEvent.click(ledge())
  expect(inSidebar()).toEqual(["note/ideas.canvas"])
})

it("keeps what was docked in its tab open as a window", () => {
  show(session("first"))
  show(canvas())
  act(() => dockView(openView(other.kind, { path: "/notes.md", projectSlug: null }), front.id))
  fireEvent.click(ledge())
  expect(openViews.get().find((view) => view.path === "/notes.md")?.dockedIn).toBeNull()
})

it("closes in the sidebar for another view, as it never floats", () => {
  show(canvas())
  fireEvent.click(ledge())
  act(() => showInSidebar(openView(other.kind, { path: "/notes.md", projectSlug: null })))
  expect(openViews.get().map((view) => view.path)).toEqual(["/notes.md"])
})

describe("a canvas with unsaved text in one of its windows", () => {
  const save = vi.fn<() => Promise<boolean>>()
  function Editor() {
    useSavesOnMove("note/ideas.canvas", save)
    return null
  }

  it.each([true, false])("goes to the sidebar only once that is stored: %s", async (isStored) => {
    save.mockResolvedValue(isStored)
    render(<Editor />)
    show(canvas())
    await act(async () => { fireEvent.click(ledge()) })
    expect(inSidebar()).toEqual(isStored ? ["note/ideas.canvas"] : [])
    expect(front.workspaceItem?.path).toBe(isStored ? undefined : "note/ideas.canvas")
  })

  it.each([true, false])("gives its place in the sidebar away and closes only once that is stored, else becomes a window: %s", async (isStored) => {
    const stored = Promise.withResolvers<boolean>()
    show(canvas())
    fireEvent.click(ledge())
    save.mockReturnValue(stored.promise)
    render(<Editor />)
    act(() => showInSidebar(openView(other.kind, { path: "/notes.md", projectSlug: null })))
    const place = () => openViews.get().find((view) => view.path === "note/ideas.canvas")?.dockedIn
    expect(inSidebar()).toEqual(["/notes.md"])
    expect(place()).toBe(PUT_AWAY)
    await act(async () => stored.resolve(isStored))
    expect(place()).toBe(isStored ? undefined : null)
  })

  it.each([true, false])("stays in the sidebar when it is back there before that is stored: %s", async (isStored) => {
    const stored = Promise.withResolvers<boolean>()
    show(canvas())
    fireEvent.click(ledge())
    save.mockReturnValue(stored.promise)
    render(<Editor />)
    let notes = ""
    act(() => {
      notes = openView(other.kind, { path: "/notes.md", projectSlug: null })
      showInSidebar(notes)
    })
    expect(inSidebar()).toEqual(["/notes.md"])
    act(() => closeView(notes))
    expect(inSidebar()).toEqual(["note/ideas.canvas"])
    await act(async () => stored.resolve(isStored))
    expect(inSidebar()).toEqual(["note/ideas.canvas"])
  })
})

it("takes the place of the canvas in the sidebar", () => {
  for (const path of ["note/first.canvas", "note/second.canvas"]) {
    show(canvas(path))
    fireEvent.click(ledge())
  }
  expect(openViews.get().map((view) => view.path)).toEqual(["note/second.canvas"])
})

it.each([
  ["far to the left", [500, 400], ["note/ideas.canvas"]],
  ["only a little", [570], []],
  ["left and back", [400, 590], []],
  ["to the right", [800], []],
])("dragged %s", (_name, xs, docked) => {
  show(canvas())
  drag(...xs)
  expect(inSidebar()).toEqual(docked)
  expect(document.querySelector("[data-ledge-landing]")).toBeNull()
})
