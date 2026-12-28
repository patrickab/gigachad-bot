// A page or image frame on the canvas: pointer-transparent content with drag band, resize corner and delete button.
"use client"

import { frameFontSize, MissingFile, useLoadFailure } from "@/components/content/MissingFile"
import type { DragPress } from "@/features/editor/canvas/selection/useCanvasDrag"
import { FRAME_RADIUS_PX, FRAME_RESIZE_TICKS } from "@/components/ui/snap-view/frame"
import { fileViewerRawUrl } from "@/lib/client"
import type { CanvasFrame } from "@/lib/domain/canvasDocument"
import { baseName } from "@/lib/paths"

interface CanvasFrameViewProps {
  frame: CanvasFrame
  /** Height / width of the rendered frame. */
  aspect: number
  /** Canvas zoom: the frame's controls keep their screen size. */
  scale: number
  onDragStart: (mode: "move" | "resize", press: DragPress) => void
  onRemove: () => void
  /** An image's height / width, once loaded. */
  onAspect: (aspect: number) => void
}

export function CanvasFrameView({ frame: f, aspect, scale, onDragStart, onRemove, onAspect }: CanvasFrameViewProps) {
  const screenPx = 1 / scale
  const w = f.width
  const h = f.width * aspect
  const rx = FRAME_RADIUS_PX * screenPx
  const dragBandHeight = 16 * screenPx
  const gripWidth = 26 * screenPx
  const deleteCenter = { x: f.x + w - 11 * screenPx, y: f.y + 11 * screenPx }
  const crossArm = 2.75 * screenPx
  const image = useLoadFailure(f.path)
  return (
    <g className="group/frame">
      <clipPath id={`frame-clip-${f.id}`}>
        <rect x={f.x} y={f.y} width={w} height={h} rx={rx} ry={rx} />
      </clipPath>
      <g clipPath={`url(#frame-clip-${f.id})`} style={{ pointerEvents: "none" }}>
        {f.kind === "page" ? (
          <rect x={f.x} y={f.y} width={w} height={h} fill="var(--surface-elevated)" />
        ) : image.hasFailed ? (
          <foreignObject x={f.x} y={f.y} width={w} height={h}>
            <MissingFile name={baseName(f.path!)} fontSize={frameFontSize(w)} className="flex h-full w-full bg-surface-elevated" />
          </foreignObject>
        ) : (
          <image
            href={fileViewerRawUrl(f.path!)}
            x={f.x} y={f.y} width={w} height={h}
            preserveAspectRatio="none"
            onError={image.onError}
            onLoad={(e) => {
              const img = e.currentTarget as unknown as SVGImageElement & { naturalWidth?: number; naturalHeight?: number }
              if (img.naturalWidth && img.naturalHeight) onAspect(img.naturalHeight / img.naturalWidth)
              else {
                const probe = new Image()
                probe.onload = () => { if (probe.naturalWidth) onAspect(probe.naturalHeight / probe.naturalWidth) }
                probe.src = fileViewerRawUrl(f.path!)
              }
            }}
          />
        )}
      </g>
      <rect x={f.x} y={f.y} width={w} height={h} rx={rx} ry={rx} fill="none" stroke="var(--divider)" strokeWidth={screenPx} style={{ pointerEvents: "none" }} />

      <rect
        x={f.x} y={f.y} width={w} height={dragBandHeight}
        fill="transparent" style={{ cursor: "grab" }}
        onPointerDown={(e) => { e.stopPropagation(); onDragStart("move", e) }}
      />
      <rect
        x={f.x + w / 2 - gripWidth / 2} y={f.y + 2.5 * screenPx} width={gripWidth} height={3.5 * screenPx} rx={1.75 * screenPx}
        fill="var(--ink-faint)"
        className="opacity-50 group-hover/frame:opacity-90 transition-opacity"
        style={{ pointerEvents: "none" }}
      />

      <g
        style={{ cursor: "nwse-resize" }}
        onPointerDown={(e) => { e.stopPropagation(); onDragStart("resize", e) }}
      >
        <rect x={f.x + w - 16 * screenPx} y={f.y + h - 16 * screenPx} width={16 * screenPx} height={16 * screenPx} fill="transparent" />
        <path
          d={FRAME_RESIZE_TICKS} transform={`translate(${f.x + w - 16 * screenPx} ${f.y + h - 16 * screenPx}) scale(${screenPx})`}
          stroke="var(--ink-faint)" strokeWidth={1.25} strokeLinecap="round" fill="none"
          className="opacity-50 group-hover/frame:opacity-90 transition-opacity"
          style={{ pointerEvents: "none" }}
        />
      </g>

      <g
        className="text-ink-faint hover:text-danger transition-colors"
        style={{ cursor: "pointer" }}
        onPointerDown={(e) => e.stopPropagation()}
        onClick={(e) => { e.stopPropagation(); onRemove() }}
      >
        <circle cx={deleteCenter.x} cy={deleteCenter.y} r={8 * screenPx} fill="transparent" />
        <path
          d={`M ${deleteCenter.x - crossArm},${deleteCenter.y - crossArm} L ${deleteCenter.x + crossArm},${deleteCenter.y + crossArm} M ${deleteCenter.x - crossArm},${deleteCenter.y + crossArm} L ${deleteCenter.x + crossArm},${deleteCenter.y - crossArm}`}
          stroke="currentColor" strokeWidth={1.5 * screenPx} strokeLinecap="round" fill="none"
        />
      </g>
    </g>
  )
}
