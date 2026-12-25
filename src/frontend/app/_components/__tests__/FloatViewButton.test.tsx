// Taking a canvas out of its tab: what was underneath shows again.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { createRef } from "react"
import { beforeEach, expect, it, vi } from "vitest"
import { TabManager, type TabManagerHandle } from "@/features/navigation/TabManager"
import { nextTab } from "@/features/navigation/tabs"
import { dockView, openViews } from "@/components/ui/snap-view/openViews"
import { openSnapView } from "@/components/ui/snap-view/defineSnapView"
import { canvasView } from "@/features/editor/snapViews"
import { showingItem, shownItem, useTab, type Tab } from "@/contexts/TabContext"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { FloatViewButton } from "../FloatViewButton"

vi.mock("@/lib/client", async (original) => ({ ...await original<object>(), onFileMove: () => () => {}, onFileRemoval: () => () => {} }))
vi.mock("@/contexts/ProjectContext", () => ({ useDisplayName: () => () => null }))

const item = { kind: "canvas" as const, path: "note/ideas.canvas", projectSlug: null }

function Content() {
  const { tab, isActive, hideItem, dropItem } = useTab()
  if (!isActive || !shownItem(tab)) return null
  return <><FloatViewButton kind={canvasView} path={item.path} /><button onClick={hideItem}>hide</button><button onClick={dropItem}>drop</button></>
}

/** The document is saved before it moves, so the click acts a moment later. */
const float = () => act(async () => { fireEvent.click(screen.getByRole("button", { name: "Float canvas" })) })

let front: Tab
const handle = createRef<TabManagerHandle>()
/** Read anew each time: a handle acts on the tabs of the render it came from. */
const manager = () => handle.current!

beforeEach(() => {
  sessionStorage.clear()
  openViews.set([])
  render(<TabManager ref={handle} onActiveTabChange={(tab) => { front = tab }}><Content /></TabManager>)
})

it("closes the canvas's own tab and returns to the one it was opened over, not to a neighbour", async () => {
  const origin = front.id
  act(() => manager().openTab(nextTab()))
  act(() => manager().openTab({ ...nextTab(), ...showingItem(item), openedFrom: origin }))
  await float()
  expect(front.id).toBe(origin)
  expect(openViews.get()).toMatchObject([{ path: item.path, dockedIn: null }])
})

it("keeps a tab that was there before the canvas and shows its chat", async () => {
  const origin = front.id
  act(() => manager().showItem(item))
  await float()
  expect(front).toMatchObject({ id: origin, workspaceItem: null })
})

it.each(["hide", "drop"])("keeps a tab whose chat was brought up since (%s)", async (action) => {
  const origin = front.id
  act(() => manager().openTab({ ...nextTab(), ...showingItem(item), openedFrom: origin }))
  const own = front.id
  fireEvent.click(screen.getByText(action))
  act(() => manager().showItem(item))
  await float()
  expect(front).toMatchObject({ id: own, workspaceItem: null })
})

it("floats the canvases docked in the tab it closes, under the one taken out", async () => {
  const origin = front.id
  act(() => manager().openTab({ ...nextTab(), ...showingItem(item), openedFrom: origin }))
  act(() => { dockView(openSnapView(canvasView, { path: "note/docked.canvas", projectSlug: null }), front.id) })
  await float()
  expect(front.id).toBe(origin)
  expect(openViews.get()).toMatchObject([{ path: "note/docked.canvas", dockedIn: null }, { path: item.path, dockedIn: null }])
})

it("takes the document out only once its unsaved text is stored", async () => {
  let isStored = false
  function Editor() {
    useSavesOnMove(item.path, async () => isStored)
    return null
  }
  render(<Editor />)
  act(() => manager().showItem(item))
  await float()
  expect(openViews.get()).toEqual([])
  expect(front.workspaceItem).toMatchObject({ path: item.path })
  isStored = true
  await float()
  expect(openViews.get()).toMatchObject([{ path: item.path, dockedIn: null }])
})

it("moves once for two clicks, and not at all when the tab shows something else once the text is stored", async () => {
  let store = () => {}
  const save = vi.fn(() => new Promise<boolean>((resolve) => { store = () => resolve(true) }))
  function Editor() {
    useSavesOnMove(item.path, save)
    return null
  }
  render(<Editor />)
  act(() => manager().showItem(item))
  await float()
  await float()
  expect(save).toHaveBeenCalledOnce()
  fireEvent.click(screen.getByText("hide"))
  await act(async () => store())
  expect(openViews.get()).toEqual([])
  expect(front.workspaceItem).toMatchObject({ path: item.path })
})
