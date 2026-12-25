import { useEffect } from "react"
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { PenLine } from "lucide-react"
import { defineSnapView, openSnapView } from "../defineSnapView"
import { useDetachDrag } from "../detachDrag"
import { dockView, openViews } from "../openViews"
import { OwnSnapContent, SnapContentLayer, SnapSlot } from "../SnapContent"
import { SnapWindows } from "../SnapWindows"

vi.mock("@/lib/client", () => ({ onFileMove: () => () => {}, onFileRemoval: () => () => {} }))

const mounts = vi.fn()
function Drawing({ path }: { path: string }) {
  useEffect(() => mounts(path), [path])
  if (path.includes("broken")) throw new Error("The canvas broke")
  return <div>drawing {path} <input aria-label={`text in ${path}`} /></div>
}
const canvasView = defineSnapView({
  kind: "canvas", noun: "canvas", icon: PenLine,
  useTitle: ({ path }) => path.replace(/^note\/|\.canvas$/g, ""),
  render: ({ path }) => <Drawing path={path} />,
  tabItem: ({ path, projectSlug }) => ({ kind: "canvas", path, projectSlug }),
})
const pageView = defineSnapView({ kind: "page", noun: "page", icon: PenLine, useTitle: ({ path }) => path, render: ({ path }) => <p>page {path}</p> })

// jsdom has no PointerEvent: without it a drag never sees its button and place
vi.stubGlobal("PointerEvent", class extends MouseEvent {})

const canvas = { path: "note/ideas.canvas", projectSlug: null }
const onOpenAsTab = vi.fn()
const onDockInSidebar = vi.fn()

beforeEach(() => {
  onOpenAsTab.mockReset()
  openViews.set([])
  HTMLElement.prototype.setPointerCapture = () => {}
  openSnapView(canvasView, canvas)
  mounts.mockReset()
  render(<><SnapContentLayer /><SnapWindows activeTabId="t1" onOpenAsTab={onOpenAsTab} onDockInSidebar={onDockInSidebar} /></>)
})

/** Drag the title bar from (400, 300) to `x`, `y`, of a window laid out at (300, 288), 560 wide; `release` false keeps holding it. */
function dragTitle(x: number, y: number, release = true) {
  const title = document.querySelector("[data-snap-bar]")!
  // jsdom lays nothing out
  screen.getByRole("dialog").getBoundingClientRect = () => new DOMRect(300, 288, 560, 420)
  fireEvent.pointerDown(title, { button: 0, pointerId: 1, clientX: 400, clientY: 300 })
  fireEvent.pointerMove(title, { pointerId: 1, clientX: x, clientY: y })
  if (release) fireEvent.pointerUp(title, { pointerId: 1, clientX: x, clientY: y })
}

it("keeps floating where it is dropped", () => {
  const before = openViews.get()[0]!
  dragTitle(340, 350)
  expect(openViews.get()[0]).toMatchObject({ dockedIn: null, rect: { x: 240, y: 338 } })
  expect(openViews.get()[0]!.rect).not.toEqual(before.rect)
  expect(onOpenAsTab).not.toHaveBeenCalled()
})

it("becomes a tab on the top bar", () => {
  dragTitle(400, 20)
  expect(onOpenAsTab).toHaveBeenCalledWith(expect.objectContaining(canvas))
})

it("docks in the tab in front at the right edge", () => {
  // The pointer is still far from the edge the window touches
  dragTitle(400 + window.innerWidth - 860 - 10, 300)
  expect(openViews.get()[0]).toMatchObject({ dockedIn: "t1" })
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
})

it("goes to the sidebar at the left edge", () => {
  // The pointer is still far from the edge the window touches
  dragTitle(120, 300)
  expect(onDockInSidebar).toHaveBeenCalledWith(expect.objectContaining(canvas))
})

it("moves along and away from an edge it touches without docking", () => {
  dragTitle(120, 300, false)
  const title = document.querySelector("[data-snap-bar]")!
  const landing = () => document.querySelector("[data-snap-drop]")!.getAttribute("data-snap-drop")
  expect(landing()).toBe("sidebar")
  fireEvent.pointerMove(title, { pointerId: 1, clientX: 400, clientY: 500 })
  expect(landing()).toBe("none")
  // In a corner the edge it reaches further into wins
  fireEvent.pointerMove(title, { pointerId: 1, clientX: 20, clientY: 60 })
  expect(landing()).toBe("sidebar")
  fireEvent.pointerUp(title, { pointerId: 1 })
})

it("shows where it would land only over a target", () => {
  dragTitle(400, 20, false)
  expect(document.querySelector("[data-snap-drop]")).toHaveAttribute("data-snap-drop", "tab")
  fireEvent.pointerUp(document.querySelector("[data-snap-bar]")!, { pointerId: 1 })
  expect(document.querySelector("[data-snap-drop]")).toBeNull()
})

it("a press on a button of the strip never drags the window", () => {
  const close = screen.getByRole("button", { name: "Close canvas" })
  fireEvent.pointerDown(close, { button: 0, pointerId: 1, clientX: 400, clientY: 300 })
  fireEvent.pointerMove(close, { pointerId: 1, clientX: 400, clientY: 20 })
  expect(document.querySelector("[data-snap-drop]")).toBeNull()
  fireEvent.click(close)
  expect(openViews.get()).toEqual([])
})

it("a click on the title bar moves nothing", () => {
  const before = openViews.get()[0]!.rect
  dragTitle(401, 301)
  expect(openViews.get()[0]!.rect).toEqual(before)
})

function Handle({ onDetach, onClick }: { onDetach: () => void; onClick?: () => void }) {
  return <button onPointerDown={useDetachDrag({ subject: canvas.path, from: "panel" }, onDetach)} onClick={onClick}>handle</button>
}

it("a handle that goes away while dragged takes the outline with it", () => {
  const onDetach = vi.fn()
  const { unmount } = render(<Handle onDetach={onDetach} />)
  const handle = screen.getByText("handle")
  fireEvent.pointerDown(handle, { button: 0, pointerId: 1, clientX: 900, clientY: 40 })
  act(() => { fireEvent.pointerMove(handle, { pointerId: 1, clientX: 500, clientY: 300 }) })
  expect(document.querySelector("[data-snap-outline]")).not.toBeNull()
  act(() => unmount())
  expect(document.querySelector("[data-snap-outline]")).toBeNull()
  expect(onDetach).not.toHaveBeenCalled()
})

it("a canvas dragged out of a tab or panel opens where it is let go, a click does not drag it", () => {
  const onDetach = vi.fn()
  const onClick = vi.fn()
  render(<Handle onDetach={onDetach} onClick={onClick} />)
  const handle = screen.getByText("handle")
  const { width } = openViews.get()[0]!.rect
  const press = (x: number, y: number) => {
    fireEvent.pointerDown(handle, { button: 0, pointerId: 1, clientX: 900, clientY: 40 })
    act(() => { fireEvent.pointerMove(handle, { pointerId: 1, clientX: x, clientY: y }) })
  }
  press(905, 44)
  expect(document.querySelector("[data-snap-outline]")).toBeNull()
  fireEvent.pointerUp(handle, { pointerId: 1 })
  fireEvent.click(handle)
  expect(onDetach).not.toHaveBeenCalled()
  expect(onClick).toHaveBeenCalledTimes(1)

  // It resists: a short pull goes back to its place and is no click either
  press(940, 60)
  expect(document.querySelector("[data-snap-outline]")).toBeNull()
  fireEvent.pointerUp(handle, { pointerId: 1 })
  fireEvent.click(handle)
  expect(onDetach).not.toHaveBeenCalled()
  expect(onClick).toHaveBeenCalledTimes(1)

  press(500, 300)
  expect(document.querySelector("[data-snap-outline]")).not.toBeNull()
  act(() => { fireEvent.pointerUp(handle, { pointerId: 1 }) })
  // The release's own click must not detach a second time
  fireEvent.click(handle)
  expect(onDetach).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ x: 500 - width / 2, y: 288, width }))
  expect(onClick).toHaveBeenCalledTimes(1)
  expect(document.querySelector("[data-snap-outline]")).toBeNull()
})

it("closes by its button", () => {
  fireEvent.click(screen.getByRole("button", { name: "Close canvas" }))
  expect(openViews.get()).toEqual([])
})

it("a canvas that breaks takes down only its own drawing and can still be closed", () => {
  vi.spyOn(console, "error").mockImplementation(() => {})
  act(() => { openSnapView(canvasView, { path: "note/broken.canvas", projectSlug: null }) })
  expect(screen.getByRole("alert")).toHaveTextContent("The canvas broke")
  expect(screen.getByText("drawing note/ideas.canvas")).toBeInTheDocument()
  const window = screen.getByRole("dialog", { name: "canvas broken" })
  fireEvent.click(within(window).getByRole("button", { name: "Close canvas" }))
  expect(openViews.get().map((open) => open.path)).toEqual([canvas.path])
})

it("the content stays mounted, with what was typed, from the window into a dock", () => {
  const field = screen.getByRole("textbox")
  fireEvent.change(field, { target: { value: "half a thought" } })
  const { id } = openViews.get()[0]!
  act(() => dockView(id, "t1"))
  const { container } = render(<SnapSlot id={id} />)
  expect(container).toContainElement(field)
  expect(field).toHaveValue("half a thought")
  expect(mounts).toHaveBeenCalledTimes(1)
})

it("a view without a tab of its own is not taken by the top bar", () => {
  act(() => { openViews.set([]); openSnapView(pageView, { path: "plot.png", projectSlug: null }) })
  expect(screen.queryByRole("button", { name: "Open as tab" })).toBeNull()
  dragTitle(400, 20)
  expect(openViews.get()[0]).toMatchObject({ kind: "page", dockedIn: null })
})

it("a tab's own content that comes back shows in the frame that stayed", async () => {
  const Tab = ({ path }: { path: string | null }) => <><SnapSlot id="own" />{path && <OwnSnapContent id="own" isInFrame>document {path}</OwnSnapContent>}</>
  const { rerender, container } = render(<Tab path="a.md" />)
  expect(container.textContent).toBe("document a.md")
  rerender(<Tab path={null} />)
  await act(() => new Promise((resolve) => { setTimeout(resolve, 5) }))
  rerender(<Tab path="b.md" />)
  expect(container.textContent).toBe("document b.md")
})
