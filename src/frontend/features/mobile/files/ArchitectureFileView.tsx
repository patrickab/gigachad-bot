// The phone's read-only view of an architecture window (`graph/<slug>/<source>.c4`): the view the source opens in, drawn
// as positioned boxes and connections from `readArchitecture`'s view nodes and edges, with one-finger pan, pinch zoom
// and a fit button.
// - No LikeC4 editor: the desktop's diagram surface is built for editing with a mouse, this one only shows
// - A source the tree does not list, or an empty one, falls back like the desktop window: the first system's view
// - Reads the workspace once; another device's later change shows after reopening
"use client"

import { useId, useRef, useState, type PointerEvent, type RefObject } from "react"
import { Minus, Plus, Scan } from "lucide-react"
import { readArchitecture } from "@/lib/client"
import type { ArchitectureView, ArchitectureViewNode, ArchitectureWorkspace } from "@/lib/domain/architecture"
import { architectureSlug, architectureSource, defaultArchitectureEntry } from "@/lib/domain/architecturePaths"
import { errorMessage } from "@/lib/utils"
import { useElementSize } from "@/hooks/useElementSize"
import { useLoaded } from "@/hooks/useLoaded"
import { useFilePainted } from "../ui"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { clampScale, connectionPath, fitCamera, MAX_SCALE, MIN_SCALE, type Camera, type Point } from "./architectureGeometry"
import { ViewControlButton, ViewControls } from "./ViewControls"

const BUTTON_ZOOM_FACTOR = 1.5

function viewForSource(workspace: ArchitectureWorkspace, source: string): ArchitectureView | null {
  const { tree, views } = workspace.model
  const entry = tree.find((candidate) => candidate.path === source) ?? defaultArchitectureEntry(tree)
  return views.find((view) => view.id === entry?.view) ?? null
}

/** An architecture window's saved view, read-only, at full size. */
export function ArchitectureFileView({ path }: { path: string }) {
  const { value: workspace, error } = useLoaded(architectureSlug(path), readArchitecture)
  useFilePainted(!!workspace, !!error)
  if (error) return <Notice text={errorMessage(error, "Could not load the architecture")} />
  if (!workspace) return <LoadingPlaceholder />
  const view = viewForSource(workspace, architectureSource(path))
  if (!view) return <Notice text="This architecture has no view to show" />
  return <ArchitectureDiagram view={view} />
}

function Notice({ text }: { text: string }) {
  return <p role="alert" className="px-4 py-6 text-center text-sm text-ink-faint">{text}</p>
}

/** The view's boxes and connections under a camera that one finger pans and two fingers zoom. */
function ArchitectureDiagram({ view }: { view: ArchitectureView }) {
  const hostRef = useRef<HTMLDivElement>(null)
  const size = useElementSize(hostRef)
  const [camera, setCamera] = useState<Camera>({ x: 0, y: 0, scale: 1 })
  const gesture = useTouchCamera(hostRef, camera, setCamera)
  const arrowId = useId()

  const fit = () => setCamera(fitCamera(view.nodes, size.width, size.height))
  const zoomAtCentre = (factor: number) => {
    const scale = clampScale(camera.scale * factor)
    const ratio = scale / camera.scale
    const centre = { x: size.width / 2, y: size.height / 2 }
    setCamera({ x: centre.x - (centre.x - camera.x) * ratio, y: centre.y - (centre.y - camera.y) * ratio, scale })
  }

  // Fit once per view, as soon as the host has a size; later resizes keep the camera the user chose
  const [fittedView, setFittedView] = useState<ArchitectureView | null>(null)
  const isMeasured = size.width > 0 && size.height > 0
  if (isMeasured && fittedView !== view) {
    setFittedView(view)
    fit()
  }

  const nodesById = new Map(view.nodes.map((node) => [node.id, node]))
  // Frames first, so the boxes inside them draw on top
  const orderedNodes = [...view.nodes].sort((a, b) => Number(b.compound) - Number(a.compound))
  return (
    <div className="relative h-full">
      <div ref={hostRef} className="h-full touch-none overflow-hidden select-none" {...gesture}>
        <svg width="100%" height="100%" role="img" aria-label={view.title}>
          <defs>
            <marker id={arrowId} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" className="fill-ink-faint" />
            </marker>
          </defs>
          <g transform={`translate(${camera.x} ${camera.y}) scale(${camera.scale})`}>
            {orderedNodes.map((node) => <NodeBox key={node.id} node={node} />)}
            {view.edges.map((edge) => {
              const source = nodesById.get(edge.source)
              const target = nodesById.get(edge.target)
              if (!source || !target) return null
              const { path, labelAt } = connectionPath(source, target, edge.bend)
              return (
                <g key={edge.id}>
                  <path d={path} fill="none" strokeWidth={1.5} markerEnd={`url(#${arrowId})`} className="stroke-ink-faint" />
                  {edge.label && <EdgeLabel text={edge.label} at={labelAt} />}
                </g>
              )
            })}
          </g>
        </svg>
      </div>
      <ViewControls>
        <ViewControlButton label="Zoom out" onClick={() => zoomAtCentre(1 / BUTTON_ZOOM_FACTOR)} disabled={camera.scale <= MIN_SCALE}>
          <Minus className="h-4 w-4" aria-hidden="true" />
        </ViewControlButton>
        <ViewControlButton label="Fit to screen" onClick={fit}>
          <Scan className="h-4 w-4" aria-hidden="true" />
        </ViewControlButton>
        <ViewControlButton label="Zoom in" onClick={() => zoomAtCentre(BUTTON_ZOOM_FACTOR)} disabled={camera.scale >= MAX_SCALE}>
          <Plus className="h-4 w-4" aria-hidden="true" />
        </ViewControlButton>
      </ViewControls>
    </div>
  )
}

/** A frame (compound) with its title at the top, or a box with its title, kind and description. */
function NodeBox({ node }: { node: ArchitectureViewNode }) {
  const { x, y, width, height } = node
  if (node.compound) {
    return (
      <g>
        <rect x={x} y={y} width={width} height={height} rx={10} strokeDasharray="6 4" className="fill-none stroke-divider-strong" />
        <foreignObject x={x} y={y} width={width} height={40}>
          <div className="truncate px-3 pt-2 text-sm font-medium text-ink-subtle">{node.title}</div>
        </foreignObject>
      </g>
    )
  }
  return (
    <g>
      <rect x={x} y={y} width={width} height={height} rx={8} className="fill-surface-elevated stroke-divider-strong" />
      <foreignObject x={x} y={y} width={width} height={height}>
        <div className="flex h-full flex-col items-center justify-center gap-1 overflow-hidden px-3 py-2 text-center">
          <span className="text-base font-medium text-ink">{node.title}</span>
          <span className="text-xs text-ink-faint">{node.kind}</span>
          {node.description && <span className="line-clamp-3 text-xs text-ink-subtle">{node.description}</span>}
        </div>
      </foreignObject>
    </g>
  )
}

const LABEL_WIDTH_PX = 160
const LABEL_HEIGHT_PX = 40

function EdgeLabel({ text, at }: { text: string; at: Point }) {
  return (
    <foreignObject x={at.x - LABEL_WIDTH_PX / 2} y={at.y - LABEL_HEIGHT_PX / 2} width={LABEL_WIDTH_PX} height={LABEL_HEIGHT_PX}>
      <div className="flex h-full items-center justify-center">
        <span className="line-clamp-2 rounded bg-paper px-1 text-center text-xs text-ink-subtle">{text}</span>
      </div>
    </foreignObject>
  )
}

interface GestureStart { camera: Camera; centre: Point; distance: number }

/** Pointer handlers moving `camera`: one pointer pans, two pinch-zoom about their centre and pan with it. */
function useTouchCamera(hostRef: RefObject<HTMLDivElement | null>, camera: Camera, setCamera: (camera: Camera) => void) {
  const pointers = useRef(new Map<number, Point>())
  const start = useRef<GestureStart | null>(null)

  const hostPoint = (event: PointerEvent): Point => {
    const rect = hostRef.current?.getBoundingClientRect()
    return { x: event.clientX - (rect?.left ?? 0), y: event.clientY - (rect?.top ?? 0) }
  }
  // The centre and spread of the pointers down now; a new pointer count restarts the gesture from the current camera
  const measure = () => {
    const points = [...pointers.current.values()]
    const centre = { x: points.reduce((sum, point) => sum + point.x, 0) / points.length, y: points.reduce((sum, point) => sum + point.y, 0) / points.length }
    const [first, second] = points
    const distance = first && second ? Math.hypot(first.x - second.x, first.y - second.y) : 0
    return { centre, distance }
  }
  const restart = () => {
    start.current = pointers.current.size === 0 ? null : { camera, ...measure() }
  }

  const onPointerDown = (event: PointerEvent) => {
    event.currentTarget.setPointerCapture(event.pointerId)
    pointers.current.set(event.pointerId, hostPoint(event))
    restart()
  }
  const onPointerMove = (event: PointerEvent) => {
    if (!pointers.current.has(event.pointerId) || !start.current) return
    pointers.current.set(event.pointerId, hostPoint(event))
    const { centre, distance } = measure()
    const begun = start.current
    const isPinch = distance > 0 && begun.distance > 0
    const scale = isPinch ? clampScale(begun.camera.scale * distance / begun.distance) : begun.camera.scale
    const ratio = scale / begun.camera.scale
    setCamera({
      x: centre.x - (begun.centre.x - begun.camera.x) * ratio,
      y: centre.y - (begun.centre.y - begun.camera.y) * ratio,
      scale,
    })
  }
  const onPointerEnd = (event: PointerEvent) => {
    pointers.current.delete(event.pointerId)
    restart()
  }
  return { onPointerDown, onPointerMove, onPointerUp: onPointerEnd, onPointerCancel: onPointerEnd }
}
