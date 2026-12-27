// Full-screen drawing pad of the composer: pen and eraser strokes, confirmed as an uploaded image attachment.
// - A failed confirm says why in the dialog and keeps the strokes, so it can be repeated
"use client"

import { useCallback, useRef, useState } from "react"
import { Check, Undo2, Trash2, Pencil } from "lucide-react"
import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { useTabActive } from "@/contexts/TabContext"
import { cn, errorMessage, isModKey } from "@/lib/utils"
import { type StrokeData, STROKE_OPTIONS as BASE_STROKE_OPTIONS, penPressure, strokeOutlinePath } from "@/lib/drawing"
import { renderStrokesToJpeg } from "@/lib/canvasExport"
import { uploadFile as apiUploadFile } from "@/lib/client"
import { ErrorText } from "@/components/ui/ErrorText"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { useEventListener } from "@/hooks/useEventListener"
import { usePaletteKey } from "@/hooks/usePaletteKey"
import { useThemeName } from "@/hooks/useThemeName"
import { readToken } from "@/lib/palette"
import type { Attachment } from "@/lib/domain/types"

const THIN_WIDTH = 3
const THICK_WIDTH = 8
/** Erase radius in px around the pointer. */
const ERASE_RADIUS = 15

// Live pen input carries no real pressure, so simulate it here. The shared base
// in lib/drawing renders already-captured strokes and leaves it off.
const STROKE_OPTIONS = { ...BASE_STROKE_OPTIONS, simulatePressure: true } as const

/** What the pointer is doing on the canvas: drawing a stroke with its points so far, or erasing (pen eraser tip). */
type PointerState = { kind: "draw"; points: number[][] } | { kind: "erase" }

/** `strokes` without those that pass within `radius` of (`x`, `y`). */
function eraseNear(strokes: StrokeData[], x: number, y: number, radius: number): StrokeData[] {
  return strokes.filter((stroke) => stroke.points.every((pt) => {
    const dx = pt[0]! - x
    const dy = pt[1]! - y
    return Math.sqrt(dx * dx + dy * dy) >= radius
  }))
}

interface DrawingCanvasProps {
  chatId: string
  /** Takes the uploaded drawing. A rejection is shown in the dialog. */
  onConfirm: (attachment: Attachment) => void | Promise<void>
  onClose: () => void
  slug?: string | null
}

export function DrawingCanvas({ chatId, onConfirm, onClose, slug = null }: DrawingCanvasProps) {
  const [strokes, setStrokes] = useState<StrokeData[]>([])
  const [pointer, setPointer] = useState<PointerState | null>(null)
  const [strokeWidth, setStrokeWidth] = useState<"thin" | "thick">("thin")
  const [isExporting, setIsExporting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // Both re-read the palette tokens below
  useThemeName()
  usePaletteKey()

  const svgRef = useRef<SVGSVGElement>(null)

  const handleUndo = useCallback(() => {
    setStrokes((prev) => prev.slice(0, -1))
  }, [])

  const isOwnKeyTarget = useIsOwnKeyTarget()
  const isTabActive = useTabActive()

  useEventListener("document", "keydown", (e) => {
    if (isTabActive && isModKey(e) && e.key === "z" && isOwnKeyTarget(e.target)) {
      e.preventDefault()
      handleUndo()
    }
  })

  const baseWidth = strokeWidth === "thin" ? THIN_WIDTH : THICK_WIDTH
  const color = readToken("ink")
  const bgColor = readToken("surfaceElevated")

  const getPointerPos = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      const svg = svgRef.current
      if (!svg) return [0, 0, 0.5]
      const rect = svg.getBoundingClientRect()
      const x = e.clientX - rect.left
      const y = e.clientY - rect.top
      return [x, y, penPressure(e)]
    },
    [],
  )

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      // Ignore touch (palm/hand), only pen and mouse draw
      if (e.pointerType === "touch") return
      // Button 5 is the pen eraser tip
      if (e.button === 5) {
        setPointer({ kind: "erase" })
        return
      }
      if (e.button !== 0) return
      ;(e.target as Element).setPointerCapture(e.pointerId)
      setPointer({ kind: "draw", points: [getPointerPos(e)] })
    },
    [getPointerPos],
  )

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      if (e.pointerType === "touch" || !pointer || !svgRef.current) return
      const pos = getPointerPos(e)
      if (pointer.kind === "erase") setStrokes((prev) => eraseNear(prev, pos[0]!, pos[1]!, ERASE_RADIUS))
      else setPointer((current) => current?.kind === "draw" ? { kind: "draw", points: [...current.points, pos] } : current)
    },
    [pointer, getPointerPos],
  )

  const handlePointerUp = useCallback((e: React.PointerEvent<SVGSVGElement>) => {
    if (e.pointerType === "touch" || !pointer) return
    setPointer(null)
    if (pointer.kind === "draw" && pointer.points.length >= 2) {
      setStrokes((prev) => [
        ...prev,
        { id: crypto.randomUUID(), points: pointer.points, color, width: baseWidth },
      ])
    }
  }, [pointer, color, baseWidth])

  const handleClear = useCallback(() => {
    setStrokes([])
    setPointer((current) => current?.kind === "draw" ? { kind: "draw", points: [] } : current)
  }, [])

  const handleConfirm = useCallback(async () => {
    if (strokes.length === 0) return
    setIsExporting(true)
    setError(null)
    try {
      const svg = svgRef.current
      if (!svg) return
      const width = svg.clientWidth || 600
      const height = svg.clientHeight || 400

      const blob = await renderStrokesToJpeg(strokes, width, height, bgColor)
      const timestamp = Date.now()
      const file = new File([blob], `drawing-${timestamp}.jpg`, { type: "image/jpeg" })
      const att = await apiUploadFile(chatId, file, slug)
      await onConfirm(att)
    } catch (cause) {
      setError(`Could not save the drawing: ${errorMessage(cause, "unknown reason")}`)
    } finally {
      setIsExporting(false)
    }
  }, [strokes, chatId, slug, onConfirm, bgColor])

  const currentPoints = pointer?.kind === "draw" ? pointer.points : []
  const currentStrokeOutline = currentPoints.length >= 2
    ? strokeOutlinePath(currentPoints, baseWidth, { ...STROKE_OPTIONS, last: false })
    : ""

  const toolClass = "rounded p-1.5 text-ink-subtle hover:text-ink hover:bg-hover disabled:opacity-30 transition-colors"
  return (
    <FloatingWindow
      onClose={onClose}
      title="Drawing"
      icon={Pencil}
      page={pointer?.kind === "erase" ? "eraser" : undefined}
      // A click outside must not discard the strokes
      dismissible={false}
      maximizable
      actions={<>
        <button aria-label="Undo stroke" onClick={handleUndo} disabled={strokes.length === 0} className={toolClass}>
          <Undo2 className="h-4 w-4" />
        </button>
        <button aria-label="Clear drawing" onClick={handleClear} disabled={strokes.length === 0} className={toolClass}>
          <Trash2 className="h-4 w-4" />
        </button>
        <button
          onClick={() => setStrokeWidth((w) => (w === "thin" ? "thick" : "thin"))}
          className={cn(
            "rounded px-2 py-1 text-[10px] font-medium transition-colors",
            strokeWidth === "thick"
              ? "text-ink bg-surface"
              : "text-ink-subtle hover:text-ink",
          )}
        >
          {strokeWidth === "thin" ? "Thin" : "Thick"}
        </button>
        <button
          onClick={handleConfirm}
          disabled={strokes.length === 0 || isExporting}
          className="button-primary flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-40"
        >
          {isExporting ? (
            <span className="h-3.5 w-3.5 shrink-0 animate-spin rounded-full border-2 border-ink-faint border-t-ink" />
          ) : (
            <Check className="h-3.5 w-3.5" />
          )}
          {isExporting ? "Saving…" : "Confirm"}
        </button>
      </>}
    >
      <div className="flex-1 min-h-0 relative">
        <svg
          ref={svgRef}
          className="w-full h-full"
          style={{ touchAction: "none" }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={handlePointerUp}
        >
          <rect width="100%" height="100%" fill="var(--surface-elevated)" />
          {strokes.map((stroke, i) => {
            const pathD = strokeOutlinePath(stroke.points, stroke.width, STROKE_OPTIONS)
            if (!pathD) return null
            return <path key={i} d={pathD} fill={stroke.color} />
          })}
          {currentStrokeOutline && (
            <path d={currentStrokeOutline} fill={color} />
          )}
        </svg>
        {/* Over the drawing: beside it, it would shrink the area the export takes */}
        <ErrorText className="pointer-events-none absolute inset-x-0 bottom-0 break-words bg-surface px-4 py-2">{error}</ErrorText>
      </div>
    </FloatingWindow>
  )
}
