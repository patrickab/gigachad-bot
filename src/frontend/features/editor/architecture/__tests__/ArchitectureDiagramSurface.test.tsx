import type { ComponentType, PointerEventHandler, ReactNode } from "react"
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { useEffect, useState } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { NodeChange } from "@xyflow/react"
import type { GraphFlowNode } from "@/features/editor/architecture/architectureFlow"
import { ArchitectureDiagramSurface, type ArchitectureDiagramSurfaceProps } from "@/features/editor/architecture/ArchitectureDiagramSurface"
import { TopBarSlot, TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import { isDraft, type DiagramGraph, type DiagramNode } from "@/features/editor/architecture/diagramGraph"

const node = (id: string, title: string, position = { x: 0, y: 0 }, extra: Partial<DiagramNode> = {}): DiagramNode =>
  ({ id, title, bullets: [], kind: "system", parent: null, compound: false, position, width: 240, height: 160, ...extra })
function Surface(props: Pick<ArchitectureDiagramSurfaceProps, "graph" | "onChange"> & Partial<ArchitectureDiagramSurfaceProps>) {
  const [detailsShown, setDetailsShown] = useState(true)
  return (
    <TopBarSlotProvider>
      <TopBarSlot name="drawing">{(ref) => <div ref={ref} />}</TopBarSlot>
      <TopBarSlot name="view">{(ref) => <div ref={ref} />}</TopBarSlot>
      <ArchitectureDiagramSurface edgeStyle="elbow" onEdgeStyleChange={() => {}} detailsShown={detailsShown} onDetailsShownChange={setDetailsShown} {...props} />
    </TopBarSlotProvider>
  )
}

const flow = vi.hoisted(() => ({
  getViewport: () => ({ x: 0, y: 0, zoom: 1 }),
  setViewport: (_viewport: { x: number, y: number, zoom: number }): void => {},
  screenToFlowPosition: (point: { x: number, y: number }) => point,
}))
const deleteKey = vi.hoisted(() => ({ onBeforeDelete: null as null | ((doomed: { nodes: Array<{ id: string, selected: boolean }>, edges: Array<{ id: string, selected: boolean }> }) => Promise<boolean>) }))
const nodeEvents = vi.hoisted(() => ({} as {
  onNodesChange: (changes: NodeChange<GraphFlowNode>[]) => void
  onNodeDragStop: (event: unknown, node: unknown, dragged: Array<{ id: string, position: { x: number, y: number } }>) => void
}))

vi.mock("@xyflow/react", async (importOriginal) => {
  const { useNodesState, useEdgesState } = await importOriginal<typeof import("@xyflow/react")>()
  return {
    ReactFlow: ({ children, nodes = [], nodeTypes = {}, onInit, onBeforeDelete, onNodesChange, onNodeDragStop, onPointerDown }: typeof nodeEvents & { children: ReactNode; onPointerDown?: PointerEventHandler; nodes?: Array<{ id: string; type?: string; selected?: boolean; draggable?: boolean; data: Record<string, unknown> }>; nodeTypes?: Record<string, ComponentType<{ data: Record<string, unknown>; selected: boolean }>>; onInit?: (instance: typeof flow) => void; onBeforeDelete?: typeof deleteKey.onBeforeDelete }) => {
      deleteKey.onBeforeDelete = onBeforeDelete ?? null
      Object.assign(nodeEvents, { onNodesChange, onNodeDragStop })
      useEffect(() => { onInit?.(flow) }, [onInit])
      return <div data-testid="flow" className="react-flow__pane" onPointerDown={onPointerDown}>{nodes.map((node) => {
        const NodeType = node.type ? nodeTypes[node.type] : undefined
        return NodeType ? <div key={node.id} className={node.selected ? "react-flow__node selected" : "react-flow__node"} data-draggable={node.draggable}><NodeType data={node.data} selected={!!node.selected} /></div> : null
      })}{children}</div>
    },
    Background: () => null,
    BaseEdge: () => null,
    NodeResizer: () => null,
    Handle: () => null,
    useInternalNode: () => undefined,
    useStore: (select: (state: { transform: [number, number, number] }) => unknown) => select({ transform: [0, 0, 1] }),
    useNodesState,
    useEdgesState,
    ConnectionMode: { Loose: "loose" },
    Position: { Top: "top", Left: "left", Right: "right", Bottom: "bottom" },
  }
})
vi.mock("@/lib/domain/edgeRouting", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/domain/edgeRouting")>(),
  // No WebAssembly here: connections stay unrouted, as before libavoid loads.
  loadRouter: () => Promise.resolve(false),
}))

// jsdom has no layout, and the surface shows nothing in a box without a size.
const isSurface = (element: HTMLElement) => element.getAttribute("aria-label") === "Architecture diagram"
beforeEach(() => {
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockImplementation(function (this: HTMLElement) { return isSurface(this) ? 800 : 0 })
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockImplementation(function (this: HTMLElement) { return isSurface(this) ? 600 : 0 })
})
afterEach(() => { vi.restoreAllMocks() })

describe("ArchitectureDiagramSurface", () => {
  it("saves a dropped container and its contents on the grid", () => {
    const onChange = vi.fn()
    const graph: DiagramGraph = { nodes: [node("shop", "Shop", { x: 0, y: 0 }, { compound: true }), node("shop.cart", "Cart", { x: 40, y: 40 }, { parent: "shop" })], edges: [] }
    render(<Surface graph={graph} onChange={onChange} />)

    act(() => nodeEvents.onNodeDragStop(null, null, [{ id: "shop", position: { x: 101, y: 21 } }]))
    const { nodes } = onChange.mock.lastCall![0] as DiagramGraph
    expect(nodes.map(({ id, position }) => [id, position])).toEqual([["shop", { x: 104, y: 24 }], ["shop.cart", { x: 144, y: 64 }]])
  })

  it("draws with the pen into a card that is not activated, and in a saved view nowhere else", async () => {
    const onChange = vi.fn()
    render(<Surface graph={{ nodes: [node("bank", "Bank")], edges: [] }} onChange={onChange} topLevelDrawing={false} />)
    const loop = (start: Element, x: number, y: number) => {
      // jsdom has no PointerEvent, so the pen is a mouse event that says it is a pen.
      const down = new MouseEvent("pointerdown", { bubbles: true, button: 0, clientX: x, clientY: y })
      Object.defineProperty(down, "pointerType", { value: "pen" })
      start.dispatchEvent(down)
      for (const [dx, dy] of [[180, 0], [180, 70], [0, 70], [2, 2]]) window.dispatchEvent(new MouseEvent("pointermove", { clientX: x + dx!, clientY: y + dy! }))
      window.dispatchEvent(new MouseEvent("pointerup"))
    }

    loop(screen.getByTestId("flow"), 600, 600)
    expect(onChange).not.toHaveBeenCalled()

    loop(screen.getByLabelText("Edit node title").closest(".react-flow__node")!, 10, 10)
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ nodes: [expect.objectContaining({ id: "bank" }), expect.objectContaining({ parent: "bank" })] }))
    // Lets the stroke's click guard expire, as it does a tick after the pen lifts.
    await act(() => new Promise((resolve) => setTimeout(resolve)))
  })

  it.each<[string, DiagramNode[]]>([
    ["on an empty canvas", []],
    ["with a card in the middle of the view", [node("bank", "Bank", { x: 280, y: 220 })]],
    ["with the view inside a container", [node("shop", "Shop", { x: -400, y: -400 }, { compound: true, width: 1600, height: 1400 }), node("shop.cart", "Cart", { x: 40, y: 40 }, { parent: "shop" })]],
  ])("adds a node from the toolbar in a free place at the top level %s", (_case, nodes) => {
    const onChange = vi.fn()
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 800, 600))
    render(<Surface graph={{ nodes, edges: [] }} onChange={onChange} />)

    fireEvent.click(screen.getByRole("button", { name: "Add node" }))
    const added = (onChange.mock.lastCall![0] as DiagramGraph).nodes.at(-1)!
    expect(added.parent).toBeNull()
    const overlaps = (other: DiagramNode) =>
      added.position.x < other.position.x + other.width && other.position.x < added.position.x + added.width
      && added.position.y < other.position.y + other.height && other.position.y < added.position.y + added.height
    expect(nodes.filter(overlaps)).toEqual([])
  })

  it("adds a node inside the visible part of the diagram while a place is free there", () => {
    const onChange = vi.fn()
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(3000, 2000, 800, 600))
    // The place nearest to the middle is above the card, but only beside it is room in the view
    const middleCard = node("bank", "Bank", { x: 3288, y: 2180 }, { width: 224, height: 240 })
    render(<Surface graph={{ nodes: [middleCard], edges: [] }} onChange={onChange} />)

    fireEvent.click(screen.getByRole("button", { name: "Add node" }))
    const { position, width, height } = (onChange.mock.lastCall![0] as DiagramGraph).nodes.at(-1)!
    expect(position.x).toBeGreaterThanOrEqual(3000)
    expect(position.y).toBeGreaterThanOrEqual(2000)
    expect(position.x + width).toBeLessThanOrEqual(3800)
    expect(position.y + height).toBeLessThanOrEqual(2600)
  })

  it("in a saved view, the Delete key and the corner X take nodes out of the view but connections still leave the model", async () => {
    const onChange = vi.fn()
    const onRemoveFromView = vi.fn()
    const graph: DiagramGraph = { nodes: [node("shop", "Shop"), node("bank", "Bank")], edges: [{ id: "shop->bank", source: "shop", target: "bank", relations: ["r1"] }] }
    render(<Surface graph={graph} onChange={onChange} onRemoveFromView={onRemoveFromView} />)

    await act(() => deleteKey.onBeforeDelete!({ nodes: [{ id: "bank", selected: true }], edges: [{ id: "shop->bank", selected: true }] }))
    expect(onRemoveFromView).toHaveBeenCalledWith(["bank"])
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ nodes: graph.nodes, edges: [] }))

    fireEvent.mouseEnter(screen.getAllByLabelText("Edit node title")[0]!)
    fireEvent.click(screen.getByLabelText("Remove from view"))
    expect(onRemoveFromView).toHaveBeenLastCalledWith(["shop"])
    expect(screen.queryByLabelText("Delete element")).toBeNull()
  })

  it("in a system view, the corner X deletes the element from the model", () => {
    const onChange = vi.fn()
    const graph: DiagramGraph = { nodes: [node("shop", "Shop"), node("bank", "Bank")], edges: [] }
    render(<Surface graph={graph} onChange={onChange} />)

    fireEvent.mouseEnter(screen.getAllByLabelText("Edit node title")[1]!)
    fireEvent.click(screen.getByLabelText("Delete element"))
    expect(onChange).toHaveBeenLastCalledWith(expect.objectContaining({ nodes: [graph.nodes[0]] }))
  })

  it("changes an activated node's kind from its kind label", () => {
    const onChange = vi.fn()
    const graph: DiagramGraph = { nodes: [node("shop", "Shop"), node("shop.db", "DB", { x: 0, y: 0 }, { kind: "container", parent: "shop" })], edges: [] }
    render(<Surface graph={graph} onChange={onChange} select="shop.db" kinds={["component", "container", "database", "system"]} />)

    const label = screen.getAllByLabelText("Kind")[1]!
    expect(label.textContent).toBe("container")
    fireEvent.click(label)
    fireEvent.click(screen.getByRole("option", { name: "database" }))
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ nodes: [graph.nodes[0], { ...graph.nodes[1], kind: "database" }] }))
  })

  it("on a read-only surface only shows a card's texts, while an editable title opens from the keyboard", () => {
    const onChange = vi.fn()
    const graph: DiagramGraph = { nodes: [node("shop", "Shop", { x: 0, y: 0 }, { bullets: ["takes orders"] })], edges: [] }
    const { rerender } = render(<Surface graph={graph} onChange={onChange} readOnly select="shop" />)
    const card = within(screen.getByTestId("flow"))

    fireEvent.click(card.getByText("Shop"))
    fireEvent.click(card.getByText(/takes orders/))
    expect(card.queryAllByRole("button")).toEqual([])
    expect(card.queryAllByRole("textbox")).toEqual([])
    expect(screen.getByTestId("flow").querySelector("[tabindex]")).toBeNull()
    expect(onChange).not.toHaveBeenCalled()

    rerender(<Surface graph={graph} onChange={onChange} />)
    fireEvent.keyDown(card.getByRole("button", { name: "Edit node title" }), { key: "Enter" })
    expect(card.getByRole("textbox", { name: "Node title" })).toBeTruthy()
  })

  it("writes a heading, then bullets, and commits them together once Enter on an empty bullet leaves the card", () => {
    const onChange = vi.fn()
    render(<Surface graph={{ nodes: [node("~draft-1", "")], edges: [] }} onChange={onChange} />)
    const committed = () => onChange.mock.calls.some(([graph]) => (graph as DiagramGraph).nodes.some((candidate) => candidate.title))

    fireEvent.click(screen.getByLabelText("Edit node title"))
    const title = screen.getByLabelText("Node title")
    fireEvent.change(title, { target: { value: "Ledger" } })
    fireEvent.keyDown(title, { key: "Enter" })
    const first = screen.getByLabelText("Node bullet")
    expect(document.activeElement).toBe(first)
    fireEvent.change(first, { target: { value: "books" } })
    fireEvent.keyDown(first, { key: "Enter" })
    const second = screen.getAllByLabelText("Node bullet")[1]!
    expect(document.activeElement).toBe(second)
    expect(committed()).toBe(false)

    act(() => { fireEvent.keyDown(second, { key: "Enter" }) })
    expect(document.activeElement).not.toBe(second)
    expect(onChange).toHaveBeenLastCalledWith(expect.objectContaining({ nodes: [expect.objectContaining({ id: "~draft-1", title: "Ledger", bullets: ["books"] })] }))
  })

  const select = (id: string, selected = true) => act(() => nodeEvents.onNodesChange([{ type: "select", id, selected }]))
  const details = () => screen.queryByRole("complementary", { name: "Details" })

  it("keeps closed details closed for the next card until the toolbar asks for them again", () => {
    render(<Surface graph={{ nodes: [node("shop", "Shop"), node("bank", "Bank")], edges: [] }} onChange={() => {}} />)
    select("shop")
    expect(within(details()!).getByText("Shop")).toBeTruthy()

    fireEvent.click(screen.getByRole("button", { name: "Close details" }))
    select("shop", false)
    select("bank")
    expect(details()).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: "Details" }))
    expect(within(details()!).getByText("Bank")).toBeTruthy()
  })

  it("shows no details for several selected cards", () => {
    render(<Surface graph={{ nodes: [node("shop", "Shop"), node("bank", "Bank")], edges: [] }} onChange={() => {}} />)
    select("shop")
    select("bank")
    expect(details()).toBeNull()
  })

  it("follows a connection in the details to the card at its other end", () => {
    const graph: DiagramGraph = { nodes: [node("shop", "Shop"), node("bank", "Bank")], edges: [{ id: "shop->bank", source: "shop", target: "bank", label: "pays", relations: ["r1"] }] }
    const { container } = render(<Surface graph={graph} onChange={() => {}} />)
    select("shop")

    fireEvent.click(within(details()!).getByRole("button", { name: /Bank/ }))
    const selected = container.querySelectorAll<HTMLElement>(".react-flow__node.selected")
    expect([...selected].map((card) => within(card).getByLabelText("Edit node title").textContent)).toEqual(["Bank"])
    expect(within(details()!).getByRole("button", { name: /Shop/ })).toBeTruthy()
  })

  it("switches connections to curved from the overflow menu, keeping the saved bends", () => {
    const onChange = vi.fn()
    const onEdgeStyleChange = vi.fn()
    const graph: DiagramGraph = { nodes: [node("shop", "Shop"), node("bank", "Bank")], edges: [{ id: "shop->bank", source: "shop", target: "bank", relations: ["r1"], path: { bend: 12 } }] }
    render(<Surface graph={graph} onChange={onChange} onEdgeStyleChange={onEdgeStyleChange} />)

    fireEvent.click(screen.getByRole("button", { name: "Connection style" }))
    expect(screen.getByRole("menuitemradio", { name: "Angled edges" })).toHaveAttribute("aria-checked", "true")

    fireEvent.click(screen.getByRole("menuitemradio", { name: "Curved edges" }))
    expect(onEdgeStyleChange).toHaveBeenCalledWith("curved")
    expect(onChange).not.toHaveBeenCalled()
  })

  it("keeps the title being edited when the graph is updated from outside", () => {
    const { rerender } = render(<Surface graph={{ nodes: [node("gateway", "Gateway")], edges: [] }} onChange={() => {}} />)
    fireEvent.click(screen.getByRole("button", { name: "Edit node title" }))
    const title = screen.getByRole("textbox", { name: "Node title" })
    fireEvent.change(title, { target: { value: "Gateway API" } })

    rerender(<Surface graph={{ nodes: [node("gateway", "Edge gateway"), node("bank", "Bank")], edges: [] }} onChange={() => {}} />)
    expect(title).toHaveFocus()
    expect(title).toHaveValue("Gateway API")
  })

  it("pastes the copied node as it was when copied, as a new draft", () => {
    const onChange = vi.fn()
    const original = node("api", "API", { x: 96, y: 96 }, { bullets: ["serves"], width: 240, height: 160 })
    const { rerender } = render(<Surface graph={{ nodes: [original], edges: [] }} onChange={onChange} select="api" />)
    fireEvent.keyDown(window, { key: "c", ctrlKey: true })

    const edited = { ...original, title: "Edited", bullets: [], position: { x: 400, y: 400 }, width: 320 }
    rerender(<Surface graph={{ nodes: [edited], edges: [] }} onChange={onChange} select="api" />)
    fireEvent.keyDown(window, { key: "v", ctrlKey: true })

    const [kept, pasted] = (onChange.mock.lastCall![0] as DiagramGraph).nodes
    expect(kept).toEqual(edited)
    const { id, ...copy } = pasted!
    expect(isDraft(id)).toBe(true)
    expect(copy).toEqual({ title: "API", bullets: ["serves"], kind: "system", parent: null, compound: false, position: { x: 120, y: 120 }, width: 240, height: 160 })
  })

  it.each([["d"], ["c", "v"]])("copies only cards inside a frame in a saved view, with Ctrl+%s", (...keys) => {
    const onChange = vi.fn()
    const nodes = [node("bank", "Bank", { x: 0, y: 0 }), node("shop", "Shop", { x: 400, y: 0 }, { compound: true }), node("shop.cart", "Cart", { x: 440, y: 40 }, { parent: "shop" })]
    render(<Surface graph={{ nodes, edges: [] }} onChange={onChange} topLevelDrawing={false} />)
    const press = () => keys.forEach((key) => fireEvent.keyDown(window, { key, ctrlKey: true }))
    const select = (ids: string[]) => act(() => nodeEvents.onNodesChange(nodes.map(({ id }) => ({ type: "select", id, selected: ids.includes(id) }))))

    select(["bank"])
    press()
    expect(onChange).not.toHaveBeenCalled()

    select(["bank", "shop.cart"])
    press()
    const added = (onChange.mock.lastCall![0] as DiagramGraph).nodes.slice(nodes.length)
    expect(added.map(({ title, parent }) => [title, parent])).toEqual([["Cart", "shop"]])
  })

  it("selects only the copy, also once it is saved under its element id", () => {
    const seen = vi.fn()
    function ControlledSurface() {
      const [graph, setGraph] = useState<DiagramGraph>({ nodes: [node("bank", "Bank")], edges: [] })
      const save = () => setGraph({ ...graph, nodes: graph.nodes.map((node, index) => isDraft(node.id) ? { ...node, id: `copy${index}` } : node) })
      return <>
        <button onClick={save}>Save drafts</button>
        <Surface graph={graph} onChange={(next) => { seen(next); setGraph(next) }} />
      </>
    }
    render(<ControlledSurface />)
    const selectedCards = () => [...screen.getByTestId("flow").querySelectorAll(".react-flow__node")].map((card) => card.classList.contains("selected"))

    act(() => nodeEvents.onNodesChange([{ type: "select", id: "bank", selected: true }]))
    fireEvent.keyDown(window, { key: "d", ctrlKey: true })
    expect(selectedCards()).toEqual([false, true])

    fireEvent.keyDown(window, { key: "d", ctrlKey: true })
    const { nodes } = seen.mock.lastCall![0] as DiagramGraph
    expect(nodes.map(({ position }) => position.x)).toEqual([0, 24, 48])

    fireEvent.click(screen.getByRole("button", { name: "Save drafts" }))
    expect(selectedCards()).toEqual([false, false, true])
  })

  describe("the camera of a surface embedded in a canvas, once the details panel takes room from it", () => {
    const BOX = { width: 800, height: 600 }
    const CARD = { x: 500, width: 240 }
    const PANEL_WIDTH = 340
    const START = { x: 0, y: 0, zoom: 1 }

    /** Selects a card that ends up behind the panel; `deliverResize` reports the box's new size as a browser does. */
    function selectCardBehindPanel() {
      const observers = new Set<ResizeObserver>()
      vi.stubGlobal("ResizeObserver", class {
        constructor(readonly report: ResizeObserverCallback) {}
        observe(this: ResizeObserver) { observers.add(this) }
        unobserve() {}
        disconnect(this: ResizeObserver) { observers.delete(this) }
      })
      let viewport = START
      let boxWidth = BOX.width
      vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockImplementation(() => boxWidth)
      vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(BOX.height)
      vi.spyOn(flow, "getViewport").mockImplementation(() => viewport)
      const setViewport = vi.spyOn(flow, "setViewport").mockImplementation((next) => { viewport = next })

      const { unmount } = render(<Surface graph={{ nodes: [node("shop", "Shop", { x: CARD.x, y: 100 })], edges: [] }} onChange={() => {}} hostScale={1} />)
      viewport = START
      setViewport.mockClear()
      select("shop")
      boxWidth -= PANEL_WIDTH
      const deliverResize = () => act(() => [...observers].forEach((observer) => {
        (observer as unknown as { report: ResizeObserverCallback }).report([{ contentRect: { width: boxWidth, height: BOX.height } } as ResizeObserverEntry], observer)
      }))
      return { deliverResize, setViewport, unmount, viewport: () => viewport, boxWidth }
    }
    afterEach(() => { vi.unstubAllGlobals() })

    it("moves to the selected card after the view has followed the resize, not before", () => {
      const { deliverResize, setViewport, viewport, boxWidth } = selectCardBehindPanel()
      expect(setViewport).not.toHaveBeenCalled()

      deliverResize()
      const [followed] = setViewport.mock.calls[0]!
      expect(followed).toEqual({ ...START, x: -PANEL_WIDTH / 2 })
      expect(CARD.x + viewport().x).toBeGreaterThanOrEqual(0)
      expect(CARD.x + CARD.width + viewport().x).toBeLessThanOrEqual(boxWidth)
    })

    it("moves nothing when the surface is gone before that", () => {
      const { deliverResize, setViewport, unmount } = selectCardBehindPanel()
      unmount()
      deliverResize()
      expect(setViewport).not.toHaveBeenCalled()
    })
  })

  /** A surface with a copy of its one card, whose graph the test changes as the server would. */
  function renderCopy() {
    const bank = node("bank", "Bank")
    let graph: DiagramGraph = { nodes: [bank], edges: [] }
    const surface = () => <Surface graph={graph} onChange={show} />
    const show = (next: DiagramGraph) => {
      graph = next
      rerender(surface())
    }
    const { rerender } = render(surface())
    act(() => nodeEvents.onNodesChange([{ type: "select", id: "bank", selected: true }]))
    fireEvent.keyDown(window, { key: "d", ctrlKey: true })

    const copy = graph.nodes[1]!
    const cards = () => [...screen.getByTestId("flow").querySelectorAll<HTMLElement>(".react-flow__node")]
    return {
      bank,
      copy,
      savedCopy: { ...copy, id: "bank2" },
      serve: (nodes: DiagramNode[]) => show({ nodes, edges: [] }),
      selected: () => cards().map((card) => card.classList.contains("selected")),
      draggable: () => cards().map((card) => card.dataset.draggable === "true"),
    }
  }

  it("holds a copy still until it is saved", () => {
    const { bank, savedCopy, serve, draggable } = renderCopy()
    expect(draggable()).toEqual([false, false])

    serve([bank, savedCopy])
    expect(draggable()).toEqual([false, true])
  })

  it("keeps a selection made before the copy is saved", () => {
    const { bank, copy, savedCopy, serve, selected } = renderCopy()
    act(() => nodeEvents.onNodesChange([{ type: "select", id: "bank", selected: true }, { type: "select", id: copy.id, selected: false }]))

    serve([bank, savedCopy])
    expect(selected()).toEqual([true, false])
  })

  it("selects no later card in place of a copy whose write was refused", () => {
    const { bank, savedCopy, serve, selected } = renderCopy()

    serve([bank])
    serve([bank, savedCopy])
    expect(selected()).toEqual([false, false])
  })

  it("edits the saved element when a draft is saved while its card is dragged", () => {
    const seen = vi.fn()
    function ControlledSurface() {
      const [graph, setGraph] = useState<DiagramGraph>({ nodes: [node("~draft-1", "Api")], edges: [] })
      return <>
        <button onClick={() => setGraph({ ...graph, nodes: [node("api2", "Api")] })}>Save drafts</button>
        <Surface graph={graph} onChange={(next) => { seen(next); setGraph(next) }} />
      </>
    }
    render(<ControlledSurface />)

    act(() => nodeEvents.onNodesChange([{ type: "position", id: "~draft-1", position: { x: 40, y: 0 }, dragging: true }]))
    fireEvent.click(screen.getByRole("button", { name: "Save drafts" }))
    fireEvent.click(screen.getByRole("button", { name: "Edit node title" }))
    const title = screen.getByRole("textbox", { name: "Node title" })
    fireEvent.change(title, { target: { value: "Gateway" } })
    fireEvent.blur(title)

    expect(seen).toHaveBeenLastCalledWith(expect.objectContaining({ nodes: [expect.objectContaining({ id: "api2", title: "Gateway" })] }))
  })

  it("commits a title once, when editing ends, not on every keystroke", async () => {
    vi.useFakeTimers()
    try {
      const seen = vi.fn()
      function ControlledSurface() {
        const [graph, setGraph] = useState<DiagramGraph>({ nodes: [node("gateway", "Gateway")], edges: [] })
        return <Surface graph={graph} onChange={(next) => { seen(next); setGraph(next) }} />
      }

      render(<ControlledSurface />)
      fireEvent.click(screen.getByRole("button", { name: "Edit node title" }))
      const title = screen.getByRole("textbox", { name: "Node title" })
      fireEvent.change(title, { target: { value: "Gateway API" } })
      await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
      expect(seen.mock.calls.some(([graph]) => graph.nodes[0].title === "Gateway API")).toBe(false)

      fireEvent.blur(title)
      expect(seen.mock.calls.at(-1)?.[0].nodes[0].title).toBe("Gateway API")
    } finally {
      vi.useRealTimers()
    }
  })
})
