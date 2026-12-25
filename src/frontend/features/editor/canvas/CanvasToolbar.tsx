// The desktop canvas toolbar: add menu, ink tools, the pointer tool, view and undo/redo controls.
"use client"

import type { ReactNode } from "react"
import { Camera, CircleDashed } from "lucide-react"
import { SEPARATOR, ToolButton, UndoRedoButtons } from "@/components/ui/ToolbarButtons"
import { InTopBar, useHasTopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import { useLiveCamera, type LiveCamera } from "@/features/editor/canvas/camera/liveCamera"
import { InkTools, type InkSettings } from "@/features/editor/canvas/ink/InkTools"
import type { CanvasTool } from "@/features/editor/canvas/selection/useRubberBand"

interface CanvasToolbarProps {
  /** The "+" popover. */
  addMenu: ReactNode
  ink: InkSettings
  tool: CanvasTool
  onToggleTool: (tool: Exclude<CanvasTool, "draw">) => void
  isErasing: boolean
  selectedCount: number
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
  /** The live camera and the zoom of the canvas around this one, for the zoom shown. */
  camera: LiveCamera
  hostScale: number
}

/** Its own component, so that a zoom renders this number and not the toolbar. */
function ZoomPercent({ camera, hostScale }: { camera: LiveCamera; hostScale: number }) {
  const percent = useLiveCamera(camera, ({ scale }) => Math.round(scale / hostScale * 100))
  return <span className="px-1.5 text-[10px] text-ink-faint tabular-nums">{percent}%</span>
}

/** Drawing tools on the left, view and history controls on the right; in the tab's top bar when it has drawing and view slots. */
export function CanvasToolbar({
  addMenu, ink, tool, onToggleTool, isErasing, selectedCount,
  onUndo, onRedo, canUndo, canRedo, camera, hostScale,
}: CanvasToolbarProps) {
  const inTopBar = useHasTopBarSlot("drawing", "view")
  const drawingTools = (
    <div className="flex items-center gap-1 shrink-0 min-w-0 px-1">
      {addMenu}
      {SEPARATOR}
      <InkTools ink={ink} />
      {SEPARATOR}
      <ToolButton icon={CircleDashed} label="Select on canvas" active={tool === "select"} onClick={() => onToggleTool("select")} />
      {isErasing && <span className="text-[10px] text-ink-faint ml-1">(eraser)</span>}
      {tool === "select" && <span className="text-[10px] text-ink-faint ml-1">(draw a lasso to select)</span>}
      {selectedCount > 0 && <span className="text-[10px] text-ink-faint ml-1">({selectedCount} selected — drag, resize or Esc)</span>}
    </div>
  )

  const viewTools = (
    <div className="flex items-center gap-1 shrink-0 px-1">
      {tool === "screenshot" && <span className="text-[10px] text-ink-faint mr-1">(drag to capture)</span>}
      <ToolButton icon={Camera} label="Capture canvas" active={tool === "screenshot"} onClick={() => onToggleTool("screenshot")} />
      {SEPARATOR}
      <UndoRedoButtons onUndo={onUndo} onRedo={onRedo} canUndo={canUndo} canRedo={canRedo} separator={SEPARATOR} />
      {SEPARATOR}
      <ZoomPercent camera={camera} hostScale={hostScale} />
    </div>
  )

  // Inline above the canvas, or portaled into the app header pills in canvas mode
  if (inTopBar) return <><InTopBar name="drawing">{drawingTools}</InTopBar><InTopBar name="view">{viewTools}</InTopBar></>
  return (
    <div className="flex items-center gap-1 shrink-0 min-w-0 px-2 py-1.5 border-b border-divider/50">
      {drawingTools}
      <div className="flex-1" />
      {viewTools}
    </div>
  )
}
