// The architecture diagram's graph: what changed between two versions, and where a view's nodes are drawn.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { COMPOUND_PADDING, COMPOUND_TITLE } from "../../../../../c4/layout"
import { diffGraph, FRAME_PADDING, FRAME_TITLE, graphFromView, growFrames, type DiagramEdge, type DiagramGraph, type DiagramNode } from "@/features/editor/architecture/diagramGraph"

const KINDS = ["actor", "component", "container", "database", "system"]

const node = (id: string, extra: Partial<DiagramNode> = {}): DiagramNode =>
  ({ id, title: id, bullets: [], kind: "system", parent: null, compound: false, position: { x: 0, y: 0 }, width: 240, height: 160, ...extra })
const edge = (source: string, target: string, relations = [`${source}-${target}`], extra: Partial<DiagramEdge> = {}): DiagramEdge =>
  ({ id: `${source}->${target}`, source, target, relations, ...extra })

const base: DiagramGraph = {
  nodes: [node("shop", { compound: true, width: 600, height: 400 }), node("shop.api", { parent: "shop", kind: "container", position: { x: 40, y: 60 } }), node("bank", { position: { x: 800, y: 0 } })],
  edges: [edge("shop.api", "bank", ["r1"])],
}

describe("diffGraph", () => {
  it("deletes only what was removed: a node keeps its connections unless they were removed too", () => {
    const nodeOnly = diffGraph(base, { ...base, nodes: base.nodes.filter((n) => n.id !== "bank") }, "index", KINDS)
    expect(nodeOnly.ops).toEqual([{ op: "delete", elements: ["bank"], relations: [] }])

    const both = diffGraph(base, { nodes: base.nodes.filter((n) => n.id !== "bank"), edges: [] }, "index", KINDS)
    expect(both.ops).toEqual([{ op: "delete", elements: ["bank"], relations: ["r1"] }])
  })

  it("keeps an untitled drawn node local, then creates it once it has a title", () => {
    const drawn = node("~draft-1", { title: "", kind: "", parent: "shop", position: { x: 100, y: 200 } })
    const untitled = diffGraph(base, { ...base, nodes: [...base.nodes, drawn] }, "index", KINDS)
    expect(untitled.ops).toEqual([])
    expect(untitled.drafts).toEqual([drawn])

    const named = diffGraph({ ...base, nodes: [...base.nodes, drawn] }, { ...base, nodes: [...base.nodes, { ...drawn, title: "Ledger", bullets: ["books", "audits"] }] }, "index", KINDS)
    expect(named.drafts).toEqual([])
    expect(named.ops).toEqual([{
      op: "addElement", parent: "shop", kind: "component", title: "Ledger", description: "books\naudits",
      layout: { view: "index", x: 100, y: 200, width: 240, height: 160 },
    }])
  })

  it("does not create a drawn node again while the write of its title is under way", () => {
    const beingCreated = node("~draft-1", { title: "Payment" })
    const untitled = node("~draft-2", { title: "" })
    const before = { ...base, nodes: [...base.nodes, beingCreated] }

    const added = diffGraph(before, { ...before, nodes: [...before.nodes, untitled] }, "index", KINDS)
    expect(added.ops).toEqual([])
    expect(added.drafts).toEqual([untitled])
  })

  it("moves a node as a layout change only, never a model edit", () => {
    const moved = diffGraph(base, { ...base, nodes: base.nodes.map((n) => n.id === "bank" ? { ...n, position: { x: 808, y: 16 } } : n) }, "index", KINDS)
    expect(moved.ops).toEqual([{ op: "layout", view: "index", nodes: { bank: { x: 808, y: 16, width: 240, height: 160 } }, edges: {} }])
  })

  it("reparents a node dropped into another compound and saves its position under the new FQN", () => {
    const dropped = diffGraph(base, { ...base, nodes: base.nodes.map((n) => n.id === "bank" ? { ...n, parent: "shop", position: { x: 300, y: 80 } } : n) }, "index", KINDS)
    expect(dropped.ops).toEqual([
      { op: "reparent", element: "bank", parent: "shop" },
      { op: "layout", view: "index", nodes: { "shop.bank": { x: 300, y: 80, width: 240, height: 160 } }, edges: {} },
    ])
  })

  it("relabels a single relationship but refuses a connection that merges several", () => {
    const single = diffGraph(base, { ...base, edges: [{ ...base.edges[0], label: "pays" }] }, "index", KINDS)
    expect(single.ops).toEqual([{ op: "setLabel", relation: "r1", label: "pays" }])

    const merged = { ...base, edges: [edge("shop.api", "bank", ["r1", "r2"])] }
    const refused = diffGraph(merged, { ...merged, edges: [{ ...merged.edges[0], label: "pays" }] }, "index", KINDS)
    expect(refused.ops).toEqual([])
    expect(refused.rejected).toMatch(/merges 2 relationships/)
  })

  it("adds a drawn connection, but not one to a node that has no title yet", () => {
    const added = diffGraph(base, { ...base, edges: [...base.edges, { ...edge("bank", "shop", []), id: "~draft-1" }] }, "index", KINDS)
    expect(added.ops).toEqual([{ op: "addRelation", source: "bank", target: "shop" }])

    const drawn = node("~draft-1", { title: "" })
    const before = { ...base, nodes: [...base.nodes, drawn] }
    const refused = diffGraph(before, { ...before, edges: [...base.edges, { ...edge("bank", "~draft-1", []), id: "~draft-2" }] }, "index", KINDS)
    expect(refused.ops).toEqual([])
    expect(refused.drafts).toEqual([drawn])
    expect(refused.rejected).toBeTruthy()
  })

  it("changes a node's kind in place", () => {
    const changed = diffGraph(base, { ...base, nodes: base.nodes.map((n) => n.id === "shop.api" ? { ...n, kind: "database" } : n) }, "index", KINDS)
    expect(changed.ops).toEqual([{ op: "setKind", element: "shop.api", kind: "database" }])
  })
})

describe("the graph drawn", () => {
  it("keeps every position and size the server answered, also with a title wider than its card", () => {
    const card = { kind: "container", description: "", parent: null, compound: false, y: 0, width: 100, height: 60 }
    const nodes = [
      { ...card, id: "shop", title: "Shop", compound: true, x: 0, width: 300, height: 200 },
      { ...card, id: "shop.a", title: "A title far wider than the card that shows it", parent: "shop", x: 4, y: 20 },
      { ...card, id: "shop.b", title: "Overlapping sibling", parent: "shop", x: 90, y: 20 },
      { ...card, id: "bank", title: "Bank", x: 290 },
    ]
    const drawn = growFrames(graphFromView({ id: "index", title: "", file: null, scope: null, editable: true, manual: true, nodes, edges: [] }).nodes)

    const placement = (n: { id: string, width: number, height: number }, x: number, y: number) => ({ id: n.id, x, y, width: n.width, height: n.height })
    expect(drawn.map((n) => placement(n, n.position.x, n.position.y))).toEqual(nodes.map((n) => placement(n, n.x, n.y)))
  })

  it("leaves the same room in a grown frame as the diagram service", () => {
    expect({ padding: FRAME_PADDING, title: FRAME_TITLE }).toEqual({ padding: COMPOUND_PADDING, title: COMPOUND_TITLE })
  })

  it("grows every frame up the tree around a child that lies outside it", () => {
    const nodes = [
      node("shop", { width: 300, height: 200 }),
      node("shop.api", { parent: "shop", position: { x: 40, y: 64 }, width: 240, height: 120 }),
      node("shop.api.cart", { parent: "shop.api", position: { x: 260, y: 100 }, width: 100, height: 60 }),
    ]
    const [shop, api, cart] = growFrames(nodes)

    expect(api).toEqual({ ...nodes[1], width: 260 + 100 + 32 - 40 })
    expect(shop).toEqual({ ...nodes[0], width: 392 + 32 })
    expect(cart).toBe(nodes[2])
  })
})
