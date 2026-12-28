// The canvas every diagram is drawn on: the app's one mount of React Flow, with its look, gestures and view controls.
// - A feature brings its cards, connections and editing handlers; useSurfaceCamera owns where the view is
// - React Flow mounts once the box has a size; mounted earlier, inside a hidden panel, it would frame nothing
// - Delete and Backspace are heard here, not by React Flow, which would take those pressed in another `KeyScope` too
// - Without a card, only an editable diagram mounts it: the first card can be drawn there
// - Load it only through a feature's Lazy module: it brings React Flow and its stylesheet along
"use client"

import { useCallback, useImperativeHandle, useLayoutEffect, useRef, useState, type ReactNode, type Ref } from "react"
import { Background, ReactFlow, useStore, type Edge, type Node, type NodeChange, type ReactFlowInstance, type ReactFlowProps } from "@xyflow/react"
import "@xyflow/react/dist/style.css"
import "./DiagramSurface.css"
import { Maximize, Minus, Plus } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { useTabActive } from "@/contexts/TabContext"
import { useEventListener } from "@/hooks/useEventListener"
import type { ViewportSize } from "@/lib/domain/viewport"
import { isEditableTarget, isModKey } from "@/lib/utils"
import { detailAtZoom, DiagramDetailContext, type DiagramDetail } from "./useDiagramDetail"
import { MAX_ZOOM, MIN_ZOOM, useSurfaceCamera, type DiagramFraming } from "./useSurfaceCamera"

const GRID_GAP = 22

export interface DiagramSurfaceHandle<FlowNode extends Node = Node, FlowEdge extends Edge = Edge> {
  /** Shows the whole graph. */
  fitAll: () => void
  /**
   * Pans by the least distance that brings the card fully into the box; an unknown id is ignored.
   * With `part`, only its top left corner of this size has to be in: the header of a frame larger than the box.
   */
  reveal: (cardId: string, part?: ViewportSize) => void
  /** Call right before a change that moves cards: the card stays at its spot on the screen. Null or a card that is gone frames the graph anew. */
  hold: (cardId: string | null) => void
  /** Runs `moveCamera` once the view has followed the resize of its box that the current render causes, if any; answers the cancel. */
  afterResize: (moveCamera: () => void) => () => void
  /** For editing code that converts between screen and diagram; null until the box has a size and, in `view` mode, there is a card. */
  flow: ReactFlowInstance<FlowNode, FlowEdge> | null
}

/** What the surface decides itself: the camera and its gestures, what `mode` stands for, and the box around React Flow. */
type SurfaceOwnedProps =
  | "defaultNodes" | "defaultEdges" | "onInit" | "onMoveStart" | "children" | "className" | "style" | "proOptions"
  | "viewport" | "defaultViewport" | "onViewportChange" | "fitView" | "fitViewOptions" | "minZoom" | "maxZoom"
  | "panOnDrag" | "panOnScroll" | "zoomOnScroll" | "zoomOnPinch" | "zoomOnDoubleClick" | "selectionOnDrag"
  | "nodesDraggable" | "nodesConnectable" | "nodesFocusable" | "edgesFocusable" | "elementsSelectable" | "disableKeyboardA11y" | "autoPanOnNodeFocus" | "deleteKeyCode"

/** React Flow's own props, such as its editing handlers, pass through unchanged. */
export interface DiagramSurfaceProps<FlowNode extends Node, FlowEdge extends Edge> extends Omit<ReactFlowProps<FlowNode, FlowEdge>, SurfaceOwnedProps> {
  /** From `nestCards`: parents before their children. */
  nodes: FlowNode[]
  edges: FlowEdge[]
  /** `view`: only the cards' own buttons take presses and keys. */
  mode: "view" | "edit"
  /** The first view, see `DiagramFraming`. */
  framing: DiagramFraming
  /** Shows the whole graph each time this turns true, e.g. when a host maximizes the diagram. */
  autoFit?: boolean
  /** Zoom of the canvas the diagram is embedded in; the diagram magnifies with it and keeps its centre as its box resizes. Leave it out elsewhere. */
  hostScale?: number
  /** Accessible name. */
  label: string
  /** The feature's controls, in a row above the canvas. */
  toolbar?: ReactNode
  /** Overlays inside the canvas box. */
  children?: ReactNode
  ref?: Ref<DiagramSurfaceHandle<FlowNode, FlowEdge>>
}

/** A diagram on a canvas to pan and zoom; fills its parent's box. */
export function DiagramSurface<FlowNode extends Node, FlowEdge extends Edge>({
  nodes, edges, mode, framing, autoFit = false, hostScale, label, toolbar, children, ref, onNodesChange, ...flowProps
}: DiagramSurfaceProps<FlowNode, FlowEdge>) {
  const isEditable = mode === "edit"
  const boxRef = useRef<HTMLDivElement>(null)
  const { flow, setFlow, firstViewport, commands, zoomIn, zoomOut, handleKeyDown, handleFocus, handleMeasured, takeCamera } =
    useSurfaceCamera<FlowNode, FlowEdge>({ boxRef, nodes, showsEmpty: isEditable, framing, autoFit, hostScale })
  useImperativeHandle(ref, () => ({ ...commands, flow }), [commands, flow])

  const isOwnKeyTarget = useIsOwnKeyTarget()
  const isTabActive = useTabActive()
  useEventListener("window", "keydown", (event) => {
    if ((event.key !== "Delete" && event.key !== "Backspace") || event.repeat || isModKey(event) || event.altKey || event.shiftKey) return
    if (!flow || isEditableTarget(event.target, { includeSelect: true }) || !isOwnKeyTarget(event.target)) return
    void flow.deleteElements({ nodes: flow.getNodes().filter((node) => node.selected), edges: flow.getEdges().filter((edge) => edge.selected) })
  }, { active: isEditable && isTabActive })

  const [detail, setDetail] = useState<DiagramDetail>("full")
  const handleNodesChange = useCallback((changes: NodeChange<FlowNode>[]) => {
    onNodesChange?.(changes)
    if (changes.some((change) => change.type === "dimensions")) handleMeasured()
  }, [onNodesChange, handleMeasured])

  const zoomScale = hostScale ?? 1
  return (
    // Its own font: a drawing canvas around the diagram sets the handwriting one
    <div className="flex h-full min-h-0 w-full min-w-0 flex-col font-sans">
      {toolbar && <div className="flex min-h-8 shrink-0 flex-wrap items-center gap-1 border-b border-divider/50 px-2">{toolbar}</div>}
      <div
        ref={boxRef} role="group" aria-label={label} tabIndex={0} data-detail={detail} onKeyDown={handleKeyDown} onPointerDownCapture={takeCamera}
        onFocus={isEditable ? handleFocus : undefined}
        // The right button pans an editable diagram
        onContextMenu={isEditable ? (event) => event.preventDefault() : undefined}
        className="diagram-surface relative isolate min-h-0 flex-1 overflow-hidden outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-divider-strong"
      >
        {firstViewport && <>
          <DiagramDetailContext.Provider value={detail}>
            <ReactFlow<FlowNode, FlowEdge>
              {...flowProps}
              nodes={nodes} edges={edges} onNodesChange={handleNodesChange}
              onInit={setFlow} defaultViewport={firstViewport} minZoom={MIN_ZOOM * zoomScale} maxZoom={MAX_ZOOM * zoomScale}
              nodesDraggable={isEditable} nodesConnectable={isEditable} elementsSelectable={isEditable}
              nodesFocusable={isEditable} edgesFocusable={isEditable} disableKeyboardA11y={!isEditable} autoPanOnNodeFocus={false}
              deleteKeyCode={null}
              // Every other gesture is the camera's
              panOnDrag={isEditable ? [0, 1, 2] : true} panOnScroll={false} zoomOnScroll={false} zoomOnPinch={false} zoomOnDoubleClick={false}
              proOptions={{ hideAttribution: true }}
            >
              <Background gap={GRID_GAP} size={1} />
              <DetailObserver onChange={setDetail} />
            </ReactFlow>
          </DiagramDetailContext.Provider>
          <div role="group" aria-label="View" className="absolute bottom-2 right-2 z-10 flex rounded-lg border border-divider bg-paper p-0.5">
            <IconButton icon={Minus} label="Zoom out" onClick={zoomOut} className={VIEW_CONTROL_CLASS} />
            <IconButton icon={Plus} label="Zoom in" onClick={zoomIn} className={VIEW_CONTROL_CLASS} />
            <IconButton icon={Maximize} label="Fit view" onClick={commands.fitAll} className={VIEW_CONTROL_CLASS} />
          </div>
        </>}
        {children}
      </div>
    </div>
  )
}

const VIEW_CONTROL_CLASS = "pointer-coarse:h-11 pointer-coarse:w-11"

/** Reports the detail level from inside React Flow, whose store holds the zoom, and only when the level changes. */
function DetailObserver({ onChange }: { onChange: (detail: DiagramDetail) => void }) {
  const detail = useStore((state) => detailAtZoom(state.transform[2]))
  useLayoutEffect(() => onChange(detail), [detail, onChange])
  return null
}
