// The architecture diagram's drawing surface: shows a graph on the shared DiagramSurface
// and hands every edit back as a whole new graph. The flow nodes are a local
// copy, re-synced from the graph; useEdgeGeometry places the connections.
// - The one selected element or connection shows its details in the shared DiagramDetails, unless the user closed them
// - Its controls render into the `drawing` and `view` slots of the surrounding TopBarSlotProvider
"use client"

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import {
  ConnectionMode, useEdgesState, useNodesState,
  type Connection, type OnBeforeDelete, type OnConnect, type OnConnectEnd, type OnNodeDrag,
} from "@xyflow/react"
import { CircleDashed, MoreHorizontal, PanelRight, Plus, RotateCcw, Trash2 } from "lucide-react"
import { DiagramDetails } from "@/components/diagram/DiagramDetails"
import { DiagramSurface, type DiagramSurfaceHandle } from "@/components/diagram/DiagramSurface"
import { reconcile } from "@/components/diagram/nestedNodes"
import { useSurfaceDrawing } from "@/features/editor/architecture/useSurfaceDrawing"
import { isBeingCreated, isDraft, nextDraftId, type DiagramEdge, type DiagramGraph } from "@/features/editor/architecture/diagramGraph"
import { centre, type EdgeStyle, type Rect } from "@/lib/domain/edgeRouting"
import { IconButton } from "@/components/ui/IconButton"
import { cn } from "@/lib/utils"
import { InTopBar } from "@/components/ui/top-bar/TopBarSlots"
import { ConnectionDetails, ElementDetails, titleOf } from "./ArchitectureDetails"
import { ArchitectureEdge, EdgeGeometryContext } from "./ArchitectureEdge"
import { ArchitectureButton, ArchitectureMenu, ArchitectureMenuItem } from "./ArchitectureMenu"
import { ArchitectureNodeCard } from "./ArchitectureNodeCard"
import { toFlowEdges, toFlowNodes, type GraphFlowEdge, type GraphFlowInstance, type GraphFlowNode, type NodePatch, type NodeRemoval } from "./architectureFlow"
import { freePlace, innermostNode, patchNode, savedDraftIds, settleDrag, takesNewNode } from "./graphEdits"
import { useEdgeGeometry } from "./useEdgeGeometry"
import { useNodeClipboard } from "./useNodeClipboard"

export interface ArchitectureDiagramSurfaceProps {
  graph: DiagramGraph
  onChange: (graph: DiagramGraph) => void
  className?: string
  readOnly?: boolean
  /** How connections are drawn: a window preference, LikeC4 has no such setting. */
  edgeStyle: EdgeStyle
  onEdgeStyleChange: (style: EdgeStyle) => void
  /** Each time this turns true, the view refits the whole graph to the frame (e.g. when its host maximizes it). */
  autoFit?: boolean
  /** Whether a selected element or connection shows its details; the host keeps it, so closed details stay closed in the next view. */
  detailsShown: boolean
  onDetailsShownChange: (shown: boolean) => void
  /** Zoom of the canvas embedding this graph, which magnifies with it; left out when the graph is maximized or standalone. */
  hostScale?: number
  /** Extra controls for the toolbar, e.g. what a view shows. */
  toolbar?: ReactNode
  /** Given (saved views), removing a node only takes it out of this view; otherwise it deletes the element from the model. */
  onRemoveFromView?: (nodeIds: string[]) => void
  /** Selects this node whenever it changes, e.g. the module a window was opened on. */
  select?: string | null
  /** The model's element kinds, offered on a selected node. */
  kinds?: readonly string[]
  /** Whether drawing outside every element creates one. A saved view has no element of its own to put it in. */
  topLevelDrawing?: boolean
}

/** Stable, so an unset `kinds` prop does not rebuild every node each render. */
const NO_KINDS: readonly string[] = []

// New nodes spawn at a 3:2 width:height ratio.
const NEW_NODE_WIDTH = 240
const NEW_NODE_HEIGHT = 160

const TOUCH_TARGET_CLASS = "pointer-coarse:h-11 pointer-coarse:w-11"

// Module-level so React Flow does not remount every card on each render.
const nodeTypes = { "architecture-node": ArchitectureNodeCard }
const edgeTypes = { "architecture-edge": ArchitectureEdge }

/** Runs `moveCamera` two frames later, once an embedded surface has moved its camera for a resize of its box; answers the cancel. */
function afterResize(moveCamera: () => void): () => void {
  let request = requestAnimationFrame(() => { request = requestAnimationFrame(moveCamera) })
  return () => cancelAnimationFrame(request)
}

/** The part of the diagram its pane shows, in flow coordinates. */
function visibleRect(flow: GraphFlowInstance, pane: Element): Rect {
  const box = pane.getBoundingClientRect()
  const start = flow.screenToFlowPosition({ x: box.left, y: box.top })
  const end = flow.screenToFlowPosition({ x: box.right, y: box.bottom })
  return { ...start, width: end.x - start.x, height: end.y - start.y }
}

/** Editor for a `DiagramGraph`: every edit is emitted through `onChange` as a whole new graph. */
export function ArchitectureDiagramSurface({ graph, onChange, className, readOnly = false, edgeStyle, onEdgeStyleChange, detailsShown, onDetailsShownChange, autoFit = false, hostScale, toolbar, onRemoveFromView, select = null, kinds = NO_KINDS, topLevelDrawing = true }: ArchitectureDiagramSurfaceProps) {
  // Callbacks read the graph through a ref so they stay stable across renders.
  const graphRef = useRef(graph)
  useLayoutEffect(() => { graphRef.current = graph }, [graph])
  const emit = useCallback((patch: Partial<DiagramGraph>) => onChange({ ...graphRef.current, ...patch }), [onChange])
  // Cards report positions in React Flow's frame, which is relative to the parent for nested nodes.
  const changeNode = useCallback((id: string, patch: NodePatch) => emit({ nodes: patchNode(graphRef.current.nodes, id, patch) }), [emit])
  // The node just created by the toolbar or a drawn shape opens straight into
  // title editing. Claimed once on mount, so a later remount of the same node
  // (tab switch, reload) doesn't grab focus again.
  const autoEditIdRef = useRef<string | null>(null)
  // Null until the surface has mounted, its `flow` null until its box has a size and, when read-only, there is a node to show.
  const [surface, setSurface] = useState<DiagramSurfaceHandle<GraphFlowNode, GraphFlowEdge> | null>(null)
  const flow = surface?.flow ?? null
  const surfaceRef = useRef(surface)
  useLayoutEffect(() => { surfaceRef.current = surface }, [surface])
  const claimAutoEdit = useCallback((id: string) => {
    if (autoEditIdRef.current !== id) return false
    autoEditIdRef.current = null
    // Where the view has no free place, the toolbar's node lies outside it
    surfaceRef.current?.reveal(id)
    return true
  }, [])
  const removalLabel = onRemoveFromView ? "Remove from view" : "Delete element"
  // One path for the corner X, the details panel and the Delete key. A draft never reached the model, so it just goes.
  const removal = useMemo<NodeRemoval | undefined>(() => readOnly ? undefined : {
    label: removalLabel,
    // `edges`: connections the same Delete key press takes, written in the same change.
    run: (ids, edges) => {
      const saved = ids.filter((id) => !isDraft(id))
      if (onRemoveFromView && saved.length > 0) onRemoveFromView(saved)
      const doomed = new Set(onRemoveFromView ? ids.filter(isDraft) : ids)
      if (doomed.size > 0 || edges) emit({ nodes: graphRef.current.nodes.filter((node) => !doomed.has(node.id)), ...(edges ? { edges } : {}) })
    },
  }, [readOnly, removalLabel, onRemoveFromView, emit])
  const changeEdgePath = useCallback((id: string, path?: DiagramEdge["path"]) => emit({ edges: graphRef.current.edges.map((edge) => edge.id === id ? { ...edge, path } : edge) }), [emit])
  const changeEdgeLabel = useCallback((id: string, label: string) => emit({ edges: graphRef.current.edges.map((edge) => edge.id === id ? { ...edge, label } : edge) }), [emit])
  const deleteEdge = useCallback((id: string) => emit({ edges: graphRef.current.edges.filter((edge) => edge.id !== id) }), [emit])
  const nodeKinds = readOnly ? NO_KINDS : kinds
  // Filled by the layout effect below before the first paint: the card callbacks read refs, which render must not touch.
  const [nodes, setNodes, onNodesChange] = useNodesState<GraphFlowNode>([])
  const selectNodes = useCallback((ids: ReadonlySet<string>) => setNodes((current) => current.map((node) => ({ ...node, selected: ids.has(node.id) }))), [setNodes])
  const [edges, setEdges, onEdgesChange] = useEdgesState<GraphFlowEdge>(toFlowEdges(graph.edges))

  // Flow state is a local copy, re-synced from the graph while keeping what React Flow owns.
  const syncedNodesRef = useRef<DiagramGraph["nodes"]>([])
  const syncNodes = useCallback((graphNodes: DiagramGraph["nodes"]) => {
    // A saved draft comes back under its element id, and stays selected under it.
    // Its drag does not carry over: React Flow ends it for the draft id, and reconcile keeps a dragged node as it is.
    const savedAs = savedDraftIds(syncedNodesRef.current, graphNodes)
    syncedNodesRef.current = graphNodes
    setNodes((current) => reconcile(
      current.map((node) => {
        const savedId = savedAs.get(node.id)
        return savedId ? { ...node, id: savedId, dragging: false } : node
      }),
      toFlowNodes(graphNodes, readOnly ? undefined : changeNode, nodeKinds, readOnly ? undefined : claimAutoEdit, removal),
    ))
  }, [changeNode, nodeKinds, claimAutoEdit, readOnly, removal, setNodes])
  useLayoutEffect(() => syncNodes(graph.nodes), [graph.nodes, syncNodes])
  useEffect(() => {
    setEdges((current) => reconcile(current, toFlowEdges(graph.edges)))
  }, [graph.edges, setEdges])
  useEffect(() => {
    if (select) selectNodes(new Set([select]))
  }, [select, selectNodes])
  // Copies are selected in the render that draws them: after the sync above, which adds their flow nodes.
  const [copiedIds, setCopiedIds] = useState<ReadonlySet<string> | null>(null)
  useLayoutEffect(() => {
    if (!copiedIds) return
    selectNodes(copiedIds)
    setEdges((current) => current.map((edge) => ({ ...edge, selected: false })))
  }, [copiedIds, selectNodes, setEdges])
  // Only an activated (selected) card moves, and none when read-only. Any other card is paper: a drag
  // on it pans (React Flow pans from non-draggable nodes), a pen draws on it,
  // and a click activates it.
  // A card being created holds still: its move would not be written, and the saved element would come back elsewhere.
  const flowNodes = useMemo(() => nodes.map((node) => {
    const isMovable = !readOnly && !!node.selected && !isBeingCreated(node.data)
    return node.draggable === isMovable ? node : { ...node, draggable: isMovable }
  }), [nodes, readOnly])
  const { cards, edgeGeometry } = useEdgeGeometry({ nodes, edges: graph.edges, edgeStyle, flow, readOnly, onPathChange: changeEdgePath, onLabelChange: changeEdgeLabel })

  const addDraft = useCallback(({ x, y, width, height }: Rect, parent: string | null) => {
    const nodes = graphRef.current.nodes
    const id = nextDraftId(nodes.map((node) => node.id))
    autoEditIdRef.current = id
    emit({ nodes: [...nodes, { id, title: "", bullets: [], kind: "", parent, compound: false, position: { x, y }, width, height }] })
  }, [emit])
  // A drawn node lands in the innermost element under its centre, so drawing
  // inside an element creates something inside it. Where nothing frames it, a
  // view without its own canvas element (a saved view) takes nothing.
  const addDrawnNode = useCallback((box: Rect) => {
    const { x, y } = centre(box)
    const parent = innermostNode(graphRef.current.nodes, x, y, new Set(), false)
    if (takesNewNode(parent, topLevelDrawing)) addDraft(box, parent)
  }, [addDraft, topLevelDrawing])
  const rootRef = useRef<HTMLDivElement>(null)
  const addNode = () => {
    const pane = rootRef.current?.querySelector(".react-flow__pane")
    if (!flow || !pane) return
    const size = { width: NEW_NODE_WIDTH, height: NEW_NODE_HEIGHT }
    addDraft({ ...freePlace(graphRef.current.nodes, size, visibleRect(flow, pane)), ...size }, null)
  }
  const { lasso, setLasso, preview, onPanePointerDown, lassoOverlay } = useSurfaceDrawing({ flow, readOnly, cards, selectNodes, setEdges, addDraft: addDrawnNode })
  useNodeClipboard({ graphRef, nodes, emit, selectCopies: setCopiedIds, topLevelDrawing, enabled: !readOnly })
  const onNodeDragStop: OnNodeDrag<GraphFlowNode> = useCallback((_event, _node, dragged) => {
    const settledNodes = settleDrag(graphRef.current.nodes, dragged)
    // In the same render as the release: a later sync would route every connection a second time, for the grid positions.
    syncNodes(settledNodes)
    emit({ nodes: settledNodes })
  }, [emit, syncNodes])
  const onConnect: OnConnect = useCallback((connection: Connection) => {
    if (!connection.source || !connection.target || connection.source === connection.target) return
    // A draft id, so it never matches the `source->target` id of a connection the view already shows.
    const id = nextDraftId(graphRef.current.edges.map((edge) => edge.id))
    emit({ edges: [...graphRef.current.edges, { id, source: connection.source, target: connection.target, relations: [] }] })
  }, [emit])
  // A drop that missed every handle still connects when it lands anywhere on
  // another node, so the target never needs pixel-precise aim.
  const onConnectEnd: OnConnectEnd = useCallback((event, state) => {
    if (state.isValid || !state.fromNode) return
    const point = "changedTouches" in event ? event.changedTouches[0] : event
    if (!point) return
    const nodeEl = document.elementsFromPoint(point.clientX, point.clientY).find((el) => el.classList.contains("react-flow__node"))
    const target = nodeEl?.getAttribute("data-id")
    if (target) onConnect({ source: state.fromNode.id, target, sourceHandle: null, targetHandle: null })
  }, [onConnect])
  // React Flow would also take a node's connections and children, but only what
  // the user selected is named; the model's delete takes the other uses along.
  // Nodes follow the view's removal (see `removal`); connections are always model edits.
  const onBeforeDelete: OnBeforeDelete<GraphFlowNode, GraphFlowEdge> = useCallback(async ({ nodes: doomed, edges: doomedEdges }) => {
    const nodeIds = doomed.filter((node) => node.selected).map((node) => node.id)
    const edgeIds = new Set(doomedEdges.filter((edge) => edge.selected).map((edge) => edge.id))
    const edges = edgeIds.size > 0 ? graphRef.current.edges.filter((edge) => !edgeIds.has(edge.id)) : undefined
    if (nodeIds.length > 0 && removal) removal.run(nodeIds, edges)
    else if (edges) emit({ edges })
    return false
  }, [emit, removal])

  // Selection lives in React Flow state, not in the graph. Only a lone selection has details, and a draft has none to show.
  const selectedIds = [...nodes, ...edges].filter((item) => item.selected).map((item) => item.id)
  const loneSelectedId = selectedIds.length === 1 ? selectedIds[0] : null
  const selectedElement = graph.nodes.find((node) => node.id === loneSelectedId && !isDraft(node.id))
  const selectedEdge = graph.edges.find((edge) => edge.id === loneSelectedId)
  const selectedElementId = selectedElement?.id
  const selectElement = (id: string) => {
    selectNodes(new Set([id]))
    setEdges((current) => current.map((edge) => ({ ...edge, selected: false })))
  }

  // The panel may cover the spot the card was pressed at
  useEffect(() => {
    // Before React Flow is ready the first view still frames everything
    if (!detailsShown || !selectedElementId || !surfaceRef.current?.flow) return
    return afterResize(() => surfaceRef.current?.reveal(selectedElementId))
  }, [detailsShown, selectedElementId])

  // Back in its canvas, the camera still shows what fitted the maximized box
  const isEmbedded = hostScale !== undefined
  const wasEmbeddedRef = useRef(isEmbedded)
  useEffect(() => {
    const hasReturned = isEmbedded && !wasEmbeddedRef.current
    wasEmbeddedRef.current = isEmbedded
    if (hasReturned) return afterResize(() => surfaceRef.current?.fitAll())
  }, [isEmbedded])

  const drawingTools = <>
    {!readOnly && <>
      {topLevelDrawing && <ArchitectureButton icon={Plus} label="Add node" iconOnly onClick={addNode} />}
      <ArchitectureButton icon={CircleDashed} label="Lasso select" iconOnly aria-pressed={lasso} onClick={() => setLasso((current) => !current)} />
    </>}
    {toolbar}
  </>
  // Nothing can be selected by hand in a read-only view, only its host's `select` opens details there
  const canShowDetails = !readOnly || selectedElement !== undefined
  const viewTools = <>
    {canShowDetails && <ArchitectureButton icon={PanelRight} label="Details" iconOnly aria-pressed={detailsShown} onClick={() => onDetailsShownChange(!detailsShown)} />}
    {!readOnly && (
      <ArchitectureMenu
        label="Connection style" align="right"
        trigger={(open, toggle) => <ArchitectureButton icon={MoreHorizontal} label="Connection style" iconOnly onClick={toggle} aria-haspopup="menu" aria-expanded={open} />}
      >
        {(close) => <>
          <ArchitectureMenuItem checked={edgeStyle === "elbow"} onClick={() => { onEdgeStyleChange("elbow"); close() }}>Angled edges</ArchitectureMenuItem>
          <ArchitectureMenuItem checked={edgeStyle === "curved"} onClick={() => { onEdgeStyleChange("curved"); close() }}>Curved edges</ArchitectureMenuItem>
        </>}
      </ArchitectureMenu>
    )}
  </>

  const elementDetails = selectedElement && <ElementDetails key={selectedElement.id} element={selectedElement} graph={graph} onSelect={selectElement} />
  const elementActions = selectedElement && !readOnly && (
    <IconButton icon={Trash2} label={removalLabel} onClick={() => removal?.run([selectedElement.id])} className={TOUCH_TARGET_CLASS} />
  )
  const edgeTitle = selectedEdge && `${titleOf(graph, selectedEdge.source)} → ${titleOf(graph, selectedEdge.target)}`
  const edgeDetails = selectedEdge && <ConnectionDetails key={selectedEdge.id} connection={selectedEdge} graph={graph} onSelect={selectElement} />
  const edgeActions = selectedEdge && !readOnly && <>
    {selectedEdge.path && <IconButton icon={RotateCcw} label="Reset connection path" onClick={() => changeEdgePath(selectedEdge.id)} className={TOUCH_TARGET_CLASS} />}
    <IconButton icon={Trash2} label="Delete connection" onClick={() => deleteEdge(selectedEdge.id)} className={TOUCH_TARGET_CLASS} />
  </>
  const details = elementDetails ?? edgeDetails ?? null

  return (
    <div ref={rootRef} className={cn("min-h-0", className)}>
      <InTopBar name="drawing">{drawingTools}</InTopBar>
      <InTopBar name="view">{viewTools}</InTopBar>
      <EdgeGeometryContext.Provider value={edgeGeometry}>
        <DiagramDetails
          label="Details" title={selectedElement?.title ?? edgeTitle} actions={elementActions || edgeActions}
          details={detailsShown ? details : null} onClose={() => onDetailsShownChange(false)}
        >
          <DiagramSurface<GraphFlowNode, GraphFlowEdge>
            ref={setSurface} label="Architecture diagram" mode={readOnly ? "view" : "edit"} framing="fit" autoFit={autoFit} hostScale={hostScale}
            nodes={flowNodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
            onNodesChange={onNodesChange} onEdgesChange={onEdgesChange} onBeforeDelete={onBeforeDelete}
            onNodeDragStop={onNodeDragStop} onPointerDown={onPanePointerDown}
            onConnect={onConnect} onConnectEnd={onConnectEnd} connectionRadius={48} connectionMode={ConnectionMode.Loose}
            elevateEdgesOnSelect
          >
            {lasso && !readOnly && <div className="absolute inset-0 z-[6] cursor-crosshair touch-none" {...lassoOverlay} />}
            {preview && (
              <svg className="pointer-events-none absolute inset-0 z-[7] h-full w-full overflow-visible" aria-hidden="true">
                <path d={preview} fill="none" className="stroke-ink-muted" strokeWidth={1.5} strokeDasharray="4 3" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            )}
          </DiagramSurface>
        </DiagramDetails>
      </EdgeGeometryContext.Provider>
    </div>
  )
}
