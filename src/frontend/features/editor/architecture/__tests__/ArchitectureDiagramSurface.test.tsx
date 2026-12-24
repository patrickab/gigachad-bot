import type { ComponentType, ReactNode } from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { useEffect, useState } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { NodeChange } from "@xyflow/react"
import type { GraphFlowNode } from "@/features/editor/architecture/architectureFlow"
import { ArchitectureDiagramSurface, type ArchitectureDiagramSurfaceProps } from "@/features/editor/architecture/ArchitectureDiagramSurface"
import { isDraft, type DiagramGraph, type DiagramNode } from "@/features/editor/architecture/diagramGraph"

const node = (id: string, title: string, position = { x: 0, y: 0 }, extra: Partial<DiagramNode> = {}): DiagramNode =>
  ({ id, title, bullets: [], kind: "system", parent: null, compound: false, position, width: 240, height: 160, ...extra })
const Surface = (props: Omit<ArchitectureDiagramSurfaceProps, "edgeStyle" | "onEdgeStyleChange"> & Partial<ArchitectureDiagramSurfaceProps>) =>
  <ArchitectureDiagramSurface edgeStyle="elbow" onEdgeStyleChange={() => {}} {...props} />

const flow = vi.hoisted(() => ({
  fitView: vi.fn(),
  screenToFlowPosition: (point: { x: number, y: number }) => point,
}))
// The surface's Delete-key handler, as React Flow would call it.
const deleteKey = vi.hoisted(() => ({ onBeforeDelete: null as null | ((doomed: { nodes: Array<{ id: string, selected: boolean }>, edges: Array<{ id: string, selected: boolean }> }) => Promise<boolean>) }))
// The surface's node handlers, as React Flow would call them for a click or a drag.
const nodeEvents = vi.hoisted(() => ({} as {
  onNodesChange: (changes: NodeChange<GraphFlowNode>[]) => void
  onNodeDragStop: (event: unknown, node: unknown, dragged: Array<{ id: string, position: { x: number, y: number } }>) => void
}))
// No WebAssembly here: connections stay unrouted, as before libavoid loads, unless a test counts the routings.
const routing = vi.hoisted(() => ({
  ready: false,
  routeEdges: vi.fn<(cards: ReadonlyArray<{ id: string, x: number, y: number }>, edges: ReadonlyArray<{ id: string }>) => Map<string, unknown>>(() => new Map()),
}))

vi.mock("@xyflow/react", async (importOriginal) => {
  const { useNodesState, useEdgesState } = await importOriginal<typeof import("@xyflow/react")>()
  return {
    ReactFlow: ({ children, nodes = [], nodeTypes = {}, onInit, onBeforeDelete, onNodesChange, onNodeDragStop }: typeof nodeEvents & { children: ReactNode; nodes?: Array<{ id: string; type?: string; selected?: boolean; data: Record<string, unknown> }>; nodeTypes?: Record<string, ComponentType<{ data: Record<string, unknown>; selected: boolean }>>; onInit?: (instance: typeof flow) => void; onBeforeDelete?: typeof deleteKey.onBeforeDelete }) => {
      deleteKey.onBeforeDelete = onBeforeDelete ?? null
      Object.assign(nodeEvents, { onNodesChange, onNodeDragStop })
      useEffect(() => { onInit?.(flow) }, [onInit])
      return <div data-testid="flow" className="react-flow__pane">{nodes.map((node) => {
        const NodeType = node.type ? nodeTypes[node.type] : undefined
        return NodeType ? <div key={node.id} className={node.selected ? "react-flow__node selected" : "react-flow__node"}><NodeType data={node.data} selected={!!node.selected} /></div> : null
      })}{children}</div>
    },
    Background: () => null,
    BaseEdge: () => null,
    NodeResizer: () => null,
    Handle: () => null,
    useInternalNode: () => undefined,
    useNodesState,
    useEdgesState,
    ConnectionMode: { Loose: "loose" },
    Position: { Top: "top", Left: "left", Right: "right", Bottom: "bottom" },
  }
})
vi.mock("@/lib/domain/edgeRouting", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/domain/edgeRouting")>(),
  loadRouter: () => Promise.resolve(routing.ready),
  routeEdges: routing.routeEdges,
}))

describe("ArchitectureDiagramSurface", () => {
  describe("routing", () => {
    const edge = (source: string, target: string) => ({ id: `${source}->${target}`, source, target, relations: [] })
    const graph: DiagramGraph = {
      nodes: [
        node("shop", "Shop", { x: 0, y: 0 }, { compound: true }), node("shop.cart", "Cart", { x: 40, y: 40 }, { parent: "shop" }),
        node("bank", "Bank", { x: 600, y: 0 }), node("mail", "Mail", { x: 600, y: 600 }),
      ],
      edges: [edge("shop.cart", "bank"), edge("bank", "mail")],
    }
    function ControlledSurface() {
      const [current, setCurrent] = useState(graph)
      // Fresh edge objects per edit, as the server's answer brings them.
      return <Surface graph={current} onChange={(next) => setCurrent({ ...next, edges: next.edges.map((item) => ({ ...item })) })} />
    }
    const move = (id: string, x: number, y: number, dragging: boolean): NodeChange<GraphFlowNode>[] => [{ type: "position", id, position: { x, y }, dragging }]
    const routedEdgeIds = () => routing.routeEdges.mock.calls.map(([, edges]) => edges.map(({ id }) => id))

    beforeEach(async () => {
      routing.ready = true
      await act(async () => { render(<ControlledSurface />) })
      expect(routedEdgeIds().at(-1)).toEqual(["shop.cart->bank", "bank->mail"])
      routing.routeEdges.mockClear()
    })
    afterEach(() => { routing.ready = false })

    it("routes nothing when a card is selected", () => {
      act(() => nodeEvents.onNodesChange([{ type: "select", id: "bank", selected: true }]))
      expect(document.querySelectorAll(".react-flow__node.selected")).toHaveLength(1)
      expect(routing.routeEdges).not.toHaveBeenCalled()
    })

    it("routes only the connections of a dragged container's cards, then all of them once for the final positions", () => {
      for (let step = 1; step <= 20; step += 1) act(() => nodeEvents.onNodesChange(move("shop", step * 5, step, true)))
      expect(routedEdgeIds()).toEqual(Array(20).fill(["shop.cart->bank"]))
      routing.routeEdges.mockClear()

      act(() => {
        nodeEvents.onNodesChange(move("shop", 101, 21, false))
        nodeEvents.onNodeDragStop(null, null, [{ id: "shop", position: { x: 101, y: 21 } }])
      })
      expect(routedEdgeIds()).toEqual([["shop.cart->bank", "bank->mail"]])
      const [finalCards] = routing.routeEdges.mock.lastCall!
      expect(finalCards.map(({ id, x, y }) => [id, x, y])).toEqual([["shop", 104, 24], ["bank", 600, 0], ["mail", 600, 600], ["shop.cart", 144, 64]])
    })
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

    loop(screen.getByLabelText("Edit node title").closest(".architecture-diagram-node")!, 10, 10)
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ nodes: [expect.objectContaining({ id: "bank" }), expect.objectContaining({ parent: "bank" })] }))
    // Lets the stroke's click guard expire, as it does a tick after the pen lifts.
    await act(() => new Promise((resolve) => setTimeout(resolve)))
  })

  it("in a saved view, the Delete key and the corner X take nodes out of the view but connections still leave the model", async () => {
    const onChange = vi.fn()
    const onRemoveFromView = vi.fn()
    const graph: DiagramGraph = { nodes: [node("shop", "Shop"), node("bank", "Bank")], edges: [{ id: "shop->bank", source: "shop", target: "bank", relations: ["r1"] }] }
    render(<Surface graph={graph} onChange={onChange} onRemoveFromView={onRemoveFromView} />)

    await act(() => deleteKey.onBeforeDelete!({ nodes: [{ id: "bank", selected: true }], edges: [{ id: "shop->bank", selected: true }] }))
    expect(onRemoveFromView).toHaveBeenCalledWith(["bank"])
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ nodes: graph.nodes, edges: [] }))

    fireEvent.mouseEnter(screen.getAllByLabelText("Edit node title")[0]!.closest(".architecture-diagram-node")!)
    fireEvent.click(screen.getByLabelText("Remove from view"))
    expect(onRemoveFromView).toHaveBeenLastCalledWith(["shop"])
    expect(screen.queryByLabelText("Delete element")).toBeNull()
  })

  it("in a system view, the corner X deletes the element from the model", () => {
    const onChange = vi.fn()
    const graph: DiagramGraph = { nodes: [node("shop", "Shop"), node("bank", "Bank")], edges: [] }
    render(<Surface graph={graph} onChange={onChange} />)

    fireEvent.mouseEnter(screen.getAllByLabelText("Edit node title")[1]!.closest(".architecture-diagram-node")!)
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
    // Still inside the card: a new node must not become an element mid-edit.
    expect(committed()).toBe(false)

    act(() => { fireEvent.keyDown(second, { key: "Enter" }) })
    expect(document.activeElement).not.toBe(second)
    expect(onChange).toHaveBeenLastCalledWith(expect.objectContaining({ nodes: [expect.objectContaining({ id: "~draft-1", title: "Ledger", bullets: ["books"] })] }))
  })

  it("switches connections to curved from the overflow menu, dropping every saved bend", () => {
    const onChange = vi.fn()
    const onEdgeStyleChange = vi.fn()
    const graph: DiagramGraph = { nodes: [node("shop", "Shop"), node("bank", "Bank")], edges: [{ id: "shop->bank", source: "shop", target: "bank", relations: ["r1"], path: { bend: 12 } }] }
    render(<Surface graph={graph} onChange={onChange} onEdgeStyleChange={onEdgeStyleChange} />)

    fireEvent.click(screen.getByRole("button", { name: "Connection style" }))
    expect(screen.getByRole("menuitemradio", { name: "Angled edges" })).toHaveAttribute("aria-checked", "true")

    fireEvent.click(screen.getByRole("menuitemradio", { name: "Curved edges" }))
    expect(onEdgeStyleChange).toHaveBeenCalledWith("curved")
    expect(onChange).toHaveBeenCalledWith({ ...graph, edges: [{ id: "shop->bank", source: "shop", target: "bank", relations: ["r1"] }] })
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
      // Every graph change is a model edit, so a pause in typing must not send one.
      await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
      expect(seen.mock.calls.some(([graph]) => graph.nodes[0].title === "Gateway API")).toBe(false)

      fireEvent.blur(title)
      expect(seen.mock.calls.at(-1)?.[0].nodes[0].title).toBe("Gateway API")
    } finally {
      vi.useRealTimers()
    }
  })
})
