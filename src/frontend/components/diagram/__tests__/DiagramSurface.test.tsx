// Tests of the camera a diagram's users rely on: what moves the view, by how much, and what does not.
// React Flow is the real one; only the box sizes it asks jsdom for are given.
import { act, cleanup, createEvent, fireEvent, render, screen } from "@testing-library/react"
import { createRef } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { Edge, Node } from "@xyflow/react"
import { KeyScope } from "@/contexts/KeyScope"
import { DiagramSurface, type DiagramSurfaceHandle, type DiagramSurfaceProps } from "../DiagramSurface"
import { nestCards, type NestableCard } from "../nestedNodes"
import { useDiagramDetail } from "../useDiagramDetail"

const BOX = { width: 800, height: 600 }
const CARD = { width: 200, height: 100 }

const DetailCard = () => <span>{useDiagramDetail()}</span>
const nodeTypes = { card: DetailCard }
const card = (id: string, x: number, y: number, parent?: string): NestableCard => ({ id, position: { x, y }, parent, ...CARD })
const flowNodes = (cards: NestableCard[]): Node[] =>
  nestCards(cards, () => ({ type: "card", data: {}, measured: CARD }))

beforeEach(() => {
  vi.useFakeTimers()
  for (const side of ["offset", "client"]) {
    vi.spyOn(HTMLElement.prototype, `${side}Width` as "offsetWidth", "get").mockReturnValue(BOX.width)
    vi.spyOn(HTMLElement.prototype, `${side}Height` as "offsetHeight", "get").mockReturnValue(BOX.height)
  }
})
afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

function renderSurface(cards: NestableCard[], props: Partial<DiagramSurfaceProps<Node, Edge>> = {}) {
  const ref = createRef<DiagramSurfaceHandle>()
  const surface = (shown: NestableCard[]) =>
    <DiagramSurface ref={ref} label="Diagram" mode="view" framing="readable-start" nodes={flowNodes(shown)} edges={[]} nodeTypes={nodeTypes} {...props} />
  const { rerender } = render(surface(cards))
  // React Flow hands out its instance after a tick, only then the first view starts to settle
  act(() => { vi.advanceTimersByTime(10) })
  act(() => { vi.advanceTimersByTime(1000) })
  const viewport = () => ref.current!.flow!.getViewport()
  return {
    handle: () => ref.current!,
    show: (shown: NestableCard[]) => act(() => rerender(surface(shown))),
    viewport,
    screenSpot: ({ position }: NestableCard) => ({ x: position.x * viewport().zoom + viewport().x, y: position.y * viewport().zoom + viewport().y }),
  }
}

it("keeps a held card at its spot on the screen when the next nodes move it", () => {
  const { handle, show, screenSpot } = renderSurface([card("plan", 0, 0), card("task", 40, 60, "plan")])
  const before = screenSpot(card("task", 40, 60))
  act(() => handle().hold("task"))
  show([card("plan", 100, 0), card("task", 340, 260, "plan")])
  expect(screenSpot(card("task", 340, 260))).toEqual(before)
})

it.each([["null", null], ["a card that is gone", "old"]])("frames the graph anew after holding %s", (_name, heldId) => {
  const { handle, show, viewport } = renderSurface([card("old", 0, 0)])
  const firstView = viewport()
  act(() => { void handle().flow!.setViewport({ x: -900, y: -900, zoom: 0.5 }) })
  act(() => handle().hold(heldId))
  show([card("new", 0, 0)])
  expect(viewport()).toEqual(firstView)
})

it("does not move for a card cut off by the box when the part to reveal is visible", () => {
  const { handle, viewport } = renderSurface([card("near", 0, 0), { ...card("frame", 300, 200), width: 3000, height: 2000 }])
  const before = viewport()
  act(() => handle().reveal("frame", CARD))
  expect(viewport()).toEqual(before)
})

it("reveals a card by the least distance, and does not move for one that is visible or unknown", () => {
  const { handle, viewport } = renderSurface([card("near", 0, 0), card("far", 2000, 0)])
  const before = viewport()
  act(() => { handle().reveal("near"); handle().reveal("unknown") })
  expect(viewport()).toEqual(before)

  act(() => handle().reveal("far"))
  const { x, y, zoom } = viewport()
  expect({ y, zoom }).toEqual({ y: before.y, zoom: before.zoom })
  const rightEdge = (2000 + CARD.width) * zoom + x
  expect(rightEdge).toBeLessThanOrEqual(BOX.width)
  expect(rightEdge).toBeGreaterThan(BOX.width - 40)
})

it.each(["fit", "readable-start"] as const)("never moves the %s view for new nodes alone", (framing) => {
  const { show, viewport } = renderSurface([card("a", 0, 0)], { framing })
  const before = viewport()
  show([card("a", 500, 500), card("b", 3000, 3000)])
  act(() => { vi.advanceTimersByTime(1000) })
  expect(viewport()).toEqual(before)
})

it("keeps the view of an empty editable diagram when a card is added after a press on it", () => {
  const { handle, show, viewport } = renderSurface([], { mode: "edit", framing: "fit" })
  expect(handle().flow).not.toBeNull()
  const before = viewport()
  fireEvent.pointerDown(screen.getByRole("group", { name: "Diagram" }))
  show([card("drawn", 500, 400)])
  act(() => { vi.advanceTimersByTime(1000) })
  expect(viewport()).toEqual(before)
})

it.each([
  ["fit", false], ["readable-start", false], ["fit", true],
] as const)("frames the first cards that reach an empty editable diagram by itself (%s, autoFit %s)", (framing, autoFit) => {
  const cards = [card("a", 900, 700), card("b", 3000, 2000)]
  const filled = renderSurface(cards, { mode: "edit", framing, autoFit })
  const expected = filled.viewport()
  cleanup()

  const { show, viewport } = renderSurface([], { mode: "edit", framing, autoFit })
  expect(viewport()).not.toEqual(expected)
  show(cards)
  expect(viewport()).toEqual(expected)
})

it("shows the whole graph when `autoFit` turns true, at the present size and at each one its host still gives it, then rests", () => {
  const boxObservers = new Set<() => void>()
  vi.stubGlobal("ResizeObserver", class {
    constructor(private readonly callback: () => void) {}
    observe(element: Element) { if (element.getAttribute("aria-label") === "Diagram") boxObservers.add(this.callback) }
    unobserve() {}
    disconnect() { boxObservers.delete(this.callback) }
  })
  const ref = createRef<DiagramSurfaceHandle>()
  const surface = (autoFit: boolean) =>
    <DiagramSurface ref={ref} label="Diagram" mode="view" framing="readable-start" autoFit={autoFit} nodes={flowNodes([card("a", 0, 0), card("b", 3000, 0)])} edges={[]} nodeTypes={nodeTypes} />
  const { rerender } = render(surface(false))
  act(() => { vi.advanceTimersByTime(1000) })
  boxObservers.clear()
  const report = () => act(() => boxObservers.forEach((callback) => callback()))
  const resizeTo = (width: number) => {
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(width)
    report()
  }
  const zoom = () => ref.current!.flow!.getViewport().zoom

  act(() => rerender(surface(true)))
  report()
  const zoomToFit = (width: number) => (width - 48) / 3200
  expect(zoom()).toBeCloseTo(zoomToFit(BOX.width))
  resizeTo(1200)
  expect(zoom()).toBeCloseTo(zoomToFit(1200))
  act(() => { vi.advanceTimersByTime(1000) })
  resizeTo(600)
  expect(zoom()).toBeCloseTo(zoomToFit(1200))
})

it("has no flow in view mode until there is a card", () => {
  expect(renderSurface([]).handle().flow).toBeNull()
})

function wheel(init: WheelEventInit & { wheelDeltaY: number }, timeStamp: number) {
  const surface = screen.getByRole("group", { name: "Diagram" })
  const event = createEvent.wheel(surface, init)
  Object.defineProperties(event, { wheelDeltaY: { value: init.wheelDeltaY }, timeStamp: { value: timeStamp } })
  fireEvent(surface, event)
}

it("zooms a mouse wheel at the pointer and pans a trackpad", () => {
  const { viewport } = renderSurface([card("a", 0, 0)])
  const start = viewport()
  const pointer = { clientX: 300, clientY: 200 }
  const underPointer = () => [(pointer.clientX - viewport().x) / viewport().zoom, (pointer.clientY - viewport().y) / viewport().zoom]
  const [flowX, flowY] = underPointer()

  wheel({ ...pointer, deltaY: -120, wheelDeltaY: 120 }, 1000)
  expect(viewport().zoom).toBeGreaterThan(start.zoom)
  expect(underPointer()[0]).toBeCloseTo(flowX!)
  expect(underPointer()[1]).toBeCloseTo(flowY!)

  const zoomed = viewport()
  wheel({ ...pointer, deltaX: 3, deltaY: 5, wheelDeltaY: -15 }, 2000)
  // The same swipe, fast enough to look like a notch
  wheel({ ...pointer, deltaY: 40, wheelDeltaY: -120 }, 2016)
  expect(viewport()).toEqual({ x: zoomed.x - 3, y: zoomed.y - 45, zoom: zoomed.zoom })
})

describe("the glide of a wheel zoom", () => {
  beforeEach(() => vi.stubGlobal("matchMedia", () => ({ matches: false })))
  const advance = (milliseconds: number) => act(() => { vi.advanceTimersByTime(milliseconds) })
  const turnNotch = () => wheel({ clientX: 300, clientY: 200, deltaY: -120, wheelDeltaY: 120 }, 1000)

  it("goes on after the event until it reaches its target", () => {
    const { viewport } = renderSurface([card("a", 0, 0)])
    const start = viewport().zoom
    turnNotch()
    const first = viewport().zoom
    expect(first).toBeGreaterThan(start)
    advance(1000)
    const reached = viewport().zoom
    expect(reached).toBeGreaterThan(first)
    advance(1000)
    expect(viewport().zoom).toBe(reached)
  })

  it("ends at a press, which may start a drag", () => {
    const { viewport } = renderSurface([card("a", 0, 0)])
    turnNotch()
    fireEvent.pointerDown(screen.getByRole("group", { name: "Diagram" }))
    const pressed = viewport()
    advance(1000)
    expect(viewport()).toEqual(pressed)
  })
})

it("keeps a ctrl+wheel over the drawing from the browser, which would zoom the page", () => {
  renderSurface([card("a", 0, 0)])
  const surface = screen.getByRole("group", { name: "Diagram" })
  const isLeftToBrowser = fireEvent.wheel(surface, { ctrlKey: true, deltaY: -100 })
  expect(isLeftToBrowser).toBe(false)
})

it("tells cards how much to show by the zoom on the screen, whatever its host's scale", () => {
  const { handle } = renderSurface([card("a", 0, 0)], { hostScale: 0.5 })
  const zoomTo = (zoom: number) => act(() => { void handle().flow!.setViewport({ x: 0, y: 0, zoom }) })
  for (const [zoom, detail] of [[0.65, "full"], [0.64, "compact"], [0.34, "minimal"]] as const) {
    zoomTo(zoom)
    expect(screen.getByText(detail)).toBeInTheDocument()
  }
})

it("brings a nested card that gets the keyboard focus into view, and moves nothing for a visible one", () => {
  const cards = [card("near", 0, 0), card("plan", 2000, 1500), card("task", 2040, 1560, "plan")]
  const { viewport, screenSpot } = renderSurface(cards, { mode: "edit" })
  const focusCard = (id: string) => act(() => document.querySelector<HTMLElement>(`.react-flow__node[data-id="${id}"]`)!.focus())
  const before = viewport()

  focusCard("near")
  expect(viewport()).toEqual(before)

  focusCard("task")
  const { x, y } = screenSpot(cards[2]!)
  const { zoom } = viewport()
  expect(zoom).toBe(before.zoom)
  expect(x).toBeGreaterThanOrEqual(0)
  expect(y).toBeGreaterThanOrEqual(0)
  expect(x + CARD.width * zoom).toBeLessThanOrEqual(BOX.width)
  expect(y + CARD.height * zoom).toBeLessThanOrEqual(BOX.height)
})

describe("deleting the selection", () => {
  function renderEditable(inScope: boolean) {
    const onNodesDelete = vi.fn()
    const ref = createRef<DiagramSurfaceHandle>()
    const nodes = flowNodes([card("a", 0, 0), card("b", 300, 0)]).map((node) => ({ ...node, selected: node.id === "a" }))
    const surface = <DiagramSurface ref={ref} label="Diagram" mode="edit" framing="readable-start" nodes={nodes} edges={[]} nodeTypes={nodeTypes} onNodesDelete={onNodesDelete} />
    render(<>
      {inScope ? <KeyScope>{surface}<button>own</button></KeyScope> : <>{surface}<button>own</button><KeyScope><button>other</button></KeyScope></>}
      {inScope && <button>other</button>}
      <input aria-label="field" />
    </>)
    act(() => { vi.advanceTimersByTime(10) })
    act(() => { vi.advanceTimersByTime(1000) })
    const press = async (target: HTMLElement, init: object) => { await act(async () => { fireEvent.keyDown(target, init) }) }
    return { onNodesDelete, press }
  }

  it.each([[false, "Delete"], [true, "Backspace"]])("takes only presses of its own key scope (in a box: %s)", async (inScope, key) => {
    const { onNodesDelete, press } = renderEditable(inScope)
    await press(screen.getByText("other"), { key })
    await press(screen.getByLabelText("field"), { key })
    await press(screen.getByText("own"), { key, ctrlKey: true })
    expect(onNodesDelete).not.toHaveBeenCalled()
    await press(screen.getByText("own"), { key })
    expect(onNodesDelete).toHaveBeenCalledOnce()
    expect(onNodesDelete.mock.calls[0]![0]).toMatchObject([{ id: "a" }])
  })
})
