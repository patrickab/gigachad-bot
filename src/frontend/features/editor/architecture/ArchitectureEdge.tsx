// One connection of the architecture diagram: a DiagramLine plus what only the editor has, the bend handle and label editing.
// - The connections of a selected card are lit, so they can be followed through a dense diagram
// - A bend always means the same: how far off the midpoint between the two card centres the connection passes, see `bendPoint`
// - Without a route (libavoid not loaded, or it cannot route this one) an elbow through that same point stands in,
//   so a connection keeps its bend when its route arrives
"use client"

import { createContext, useContext, useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent as ReactPointerEvent } from "react"
import { useStore, type EdgeProps } from "@xyflow/react"
import { DiagramLine } from "@/components/diagram/DiagramLine"
import type { DiagramEdge } from "@/features/editor/architecture/diagramGraph"
import { useDiagramDetail } from "@/components/diagram/useDiagramDetail"
import { trackPointer } from "@/lib/pointer"
import { cn } from "@/lib/utils"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import {
  bendPoint, bendThrough, orthogonalRoute, polylineMidpoint,
  type EdgeAttachment, type EdgeStyle, type Point, type RouteCard, type Side,
} from "@/lib/domain/edgeRouting"
import type { GraphFlowEdge } from "./architectureFlow"
import "./ArchitectureEdge.css"

/** What the surface lets a user do to a connection; absent when read-only. */
export interface EdgeEdits {
  onPathChange: (id: string, path?: DiagramEdge["path"]) => void
  onLabelChange: (id: string, label: string) => void
  toFlowPoint: (x: number, y: number) => Point | undefined
  /** A bend being dragged, so the route follows the pointer before it is saved; null when the drag ends. */
  onBendPreview: (id: string, bend: number | null) => void
}

/** Everything an edge needs to place itself: the live card rectangles and what was computed from them. */
export interface EdgeGeometry {
  edgeStyle: EdgeStyle
  cards: ReadonlyMap<string, RouteCard>
  attachments: ReadonlyMap<string, EdgeAttachment>
  /** libavoid's routes, clear of every card a connection does not join; null until the router has loaded. */
  routes: ReadonlyMap<string, Point[]> | null
  bendPreview: { id: string, bend: number } | null
  edit?: EdgeEdits
}

export const EdgeGeometryContext = createContext<EdgeGeometry>({ edgeStyle: "elbow", cards: new Map(), attachments: new Map(), routes: null, bendPreview: null })

/** How far a stand-in elbow leaves a card before it turns. */
const STUB_LENGTH = 16

const OUTWARD: Record<Side, Point> = { top: { x: 0, y: -1 }, right: { x: 1, y: 0 }, bottom: { x: 0, y: 1 }, left: { x: -1, y: 0 } }

const stubEnd = ({ x, y, position }: EdgeAttachment["source"]): Point =>
  ({ x: x + OUTWARD[position].x * STUB_LENGTH, y: y + OUTWARD[position].y * STUB_LENGTH })

/** The two corners an elbow between two points may turn at. */
const cornersBetween = (a: Point, b: Point): Point[] => [{ x: b.x, y: a.y }, { x: a.x, y: b.y }]

/** How the path a-b-c goes on at b: straight, around a corner, or back over itself. */
function turnAt(a: Point, b: Point, c: Point): "straight" | "corner" | "back" {
  const before = { x: b.x - a.x, y: b.y - a.y }
  const after = { x: c.x - b.x, y: c.y - b.y }
  if (Math.abs(before.x * after.y - before.y * after.x) > 0.01) return "corner"
  return before.x * after.x + before.y * after.y < 0 ? "back" : "straight"
}

const TURN_COST = { straight: 0, corner: 1, back: 100 }

/** An elbow between two attach points that passes `via`, of the possible ones the one with the fewest turns. */
function elbowThrough({ source, target }: EdgeAttachment, via: Point): Point[] {
  const start = stubEnd(source)
  const end = stubEnd(target)
  const elbows = cornersBetween(start, via).flatMap((first) => cornersBetween(via, end).map((second) => {
    const stops = [source, start, first, via, second, end, target]
    const points = stops.filter((point, index) => index === 0 || Math.hypot(point.x - stops[index - 1].x, point.y - stops[index - 1].y) > 0.01)
    const turns = points.slice(1, -1).map((point, index) => turnAt(points[index], point, points[index + 2]))
    // Rounding a corner at `via` would miss it, so that one weighs more than any detour
    const turnsAtVia = turns[points.indexOf(via) - 1] === "corner"
    const cost = turns.reduce((sum, turn) => sum + TURN_COST[turn], turnsAtVia ? 10 : 0)
    return { points: points.filter((_, index) => index === 0 || index === points.length - 1 || turns[index - 1] !== "straight"), cost }
  }))
  return elbows.reduce((best, elbow) => elbow.cost < best.cost ? elbow : best).points
}

/** The arrow keys that nudge the bend, and the way each moves it. */
const NUDGES: Partial<Record<string, Point>> = {
  ArrowUp: OUTWARD.top, ArrowRight: OUTWARD.right, ArrowDown: OUTWARD.bottom, ArrowLeft: OUTWARD.left,
}

export function ArchitectureEdge({ id, source, target, data, selected }: EdgeProps<GraphFlowEdge>) {
  const { edgeStyle, cards, attachments, routes, bendPreview, edit } = useContext(EdgeGeometryContext)
  const stopDragRef = useRef<(() => void) | null>(null)
  // End a drag still running at unmount so its window listeners do not leak.
  useEffect(() => () => stopDragRef.current?.(), [])
  const joinsSelectedCard = useStore(({ nodeLookup }) => !!nodeLookup.get(source)?.selected || !!nodeLookup.get(target)?.selected)
  const detail = useDiagramDetail()
  const [editingLabel, setEditingLabel] = useState(false)
  // Deselecting ends label editing.
  useResetOnChange(selected, (isSelected) => { if (!isSelected) setEditingLabel(false) })
  useEscapeLayer(() => setEditingLabel(false), !!selected && editingLabel && !!edit)
  // The label reaches the model once, when editing ends, not on every keystroke.
  const [labelDraft, setLabelDraft] = useState("")
  const commitLabel = () => {
    setEditingLabel(false)
    if (labelDraft.trim() !== (data?.label ?? "")) edit?.onLabelChange(id, labelDraft.trim())
  }

  const savedBend = data?.path?.bend ?? 0
  const bend = bendPreview?.id === id ? bendPreview.bend : savedBend
  const route = routes?.get(id)
  const attachment = attachments.get(id)
  const sourceCard = cards.get(source)
  const targetCard = cards.get(target)
  const via = useMemo(() => bend && sourceCard && targetCard ? bendPoint(sourceCard, targetCard, bend) : null, [bend, sourceCard, targetCard])
  const points = useMemo(() => {
    if (route) return route
    if (!attachment) return []
    return via ? elbowThrough(attachment, via) : orthogonalRoute(attachment.source, attachment.target, 0).points
  }, [route, attachment, via])

  if (!sourceCard || !targetCard || points.length < 2) return null
  const handle = via ?? polylineMidpoint(points)

  const startLabelEdit = () => {
    if (!edit) return
    setLabelDraft(data?.label ?? "")
    setEditingLabel(true)
  }
  const startDrag = (event: ReactPointerEvent<SVGGElement>) => {
    event.preventDefault()
    event.stopPropagation()
    // The latest bend, read when the drag ends: a parent update must not run inside a state updater.
    let latest: number | null = null
    stopDragRef.current = trackPointer(
      (pointer) => {
        const point = edit?.toFlowPoint(pointer.clientX, pointer.clientY)
        if (!point) return
        latest = bendThrough(sourceCard, targetCard, point)
        edit?.onBendPreview(id, latest)
      },
      () => {
        stopDragRef.current = null
        edit?.onBendPreview(id, null)
        if (latest !== null) edit?.onPathChange(id, { bend: latest })
      },
    )
  }
  const nudge = (event: KeyboardEvent<SVGGElement>) => {
    const direction = NUDGES[event.key]
    if (!direction) return
    event.preventDefault()
    // A connection without a bend starts from where its handle is
    const bendAtHandle = bendThrough(sourceCard, targetCard, handle)
    const moved = bendThrough(sourceCard, targetCard, { x: handle.x + direction.x, y: handle.y + direction.y }) - bendAtHandle
    // A key along the connection moves nothing
    if (Math.abs(moved) < 0.01) return
    edit?.onPathChange(id, { bend: bendAtHandle + Math.sign(moved) * (event.shiftKey ? 10 : 1) })
  }

  const isLabelEdited = !!selected && editingLabel && !!edit
  const label = isLabelEdited
    ? (
      <input
        autoFocus aria-label="Connection label" placeholder="Label" value={labelDraft}
        onChange={(event) => setLabelDraft(event.target.value)} onBlur={commitLabel}
        // Else selecting a word by double click would start the edit over
        onDoubleClick={(event) => event.stopPropagation()}
        onKeyDown={(event) => {
          if (event.key === "Enter") { event.preventDefault(); event.currentTarget.blur() }
          else if (event.key === "Escape") { event.preventDefault(); setEditingLabel(false) }
        }}
        className="block nodrag nopan nowheel h-7 w-36 rounded-md bg-surface-elevated px-2 text-center text-ink outline-none ring-1 ring-inset ring-ink-muted/40 placeholder:text-ink-faint focus:ring-ink-muted/70 pointer-coarse:h-11"
      />
    )
    // Zoomed out it is drawn larger, where a second line would reach the card above
    : data?.label && <span className={cn("block w-max rounded bg-paper px-1 text-center", detail === "full" ? "max-w-24 text-balance break-words" : "max-w-36 truncate")}>{data.label}</span>

  return (
    <g onDoubleClick={startLabelEdit}>
      <DiagramLine points={points} shape={edgeStyle} selected={selected} emphasis={joinsSelectedCard ? "lit" : "normal"} label={label} labelAbove={handle} isLabelEdited={isLabelEdited}>
        {selected && edit && (
          <g role="button" tabIndex={0} aria-label="Adjust connection curve" aria-keyshortcuts={Object.keys(NUDGES).join(" ")}
            transform={`translate(${handle.x} ${handle.y})`} className="architecture-bend-handle nodrag nopan" onPointerDown={startDrag} onKeyDown={nudge}>
            <circle className="architecture-bend-handle-reach" />
            <circle className="architecture-bend-handle-knob" />
          </g>
        )}
      </DiagramLine>
    </g>
  )
}
