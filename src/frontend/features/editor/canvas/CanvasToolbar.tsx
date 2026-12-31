// The canvas toolbar, shown in the tab's top bar when that has a place for it: add menu, tools, view and undo controls.
"use client"

import type { ReactNode } from "react"
import { Camera, CircleDashed } from "lucide-react"
import { SEPARATOR, ToolButton, UndoRedoButtons } from "@/components/ui/ToolbarButtons"
import { InTopBar, useHasTopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import type { LiveCamera } from "@/features/editor/canvas/camera/liveCamera"
import { DiagramLookSwitch, DiagramTools } from "@/features/editor/canvas/diagram/DiagramTools"
import type { DiagramTool } from "@/features/editor/canvas/diagram/useDiagram"
import { InkTools, type InkSettings } from "@/features/editor/canvas/ink/InkTools"
import type { CanvasTool } from "@/features/editor/canvas/selection/useRubberBand"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { useStore } from "@/hooks/useStore"

interface CanvasToolbarProps {
  addMenu: ReactNode
  ink: InkSettings
  tool: CanvasTool
  onToggleTool: (tool: Exclude<CanvasTool, "draw">) => void
  diagramTool: DiagramTool | null
  onPickDiagramTool: (tool: DiagramTool | null) => void
  isErasing: boolean
  selectedCount: number
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
  camera: LiveCamera
  hostScale: number
  onFit: () => void
}

/** Its own component, so that a zoom renders this number and not the toolbar. */
function ZoomPercent({ camera, hostScale, onFit }: { camera: LiveCamera; hostScale: number; onFit: () => void }) {
  const percent = useStore(camera, ({ scale }) => Math.round(scale / hostScale * 100))
  return <button type="button" aria-label="Show everything" onClick={onFit} className="rounded-full px-1.5 py-1 text-[10px] text-ink-faint tabular-nums transition-colors hover:bg-hover hover:text-ink">{percent}%</button>
}

export function CanvasToolbar({
  addMenu, ink, tool, onToggleTool, diagramTool, onPickDiagramTool, isErasing, selectedCount,
  onUndo, onRedo, canUndo, canRedo, camera, hostScale, onFit,
}: CanvasToolbarProps) {
  const [look, setLook] = useDeviceSetting(DEVICE_SETTINGS.drawingLook)
  const inTopBar = useHasTopBarSlot("drawing", "view")
  const drawingTools = (
    <div className="flex items-center gap-1 shrink-0 min-w-0 px-1">
      {addMenu}
      {SEPARATOR}
      <InkTools ink={ink} />
      {SEPARATOR}
      <DiagramTools tool={diagramTool} onPick={onPickDiagramTool} />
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
      <DiagramLookSwitch look={look} onChange={setLook} />
      <ToolButton icon={Camera} label="Capture canvas" active={tool === "screenshot"} onClick={() => onToggleTool("screenshot")} />
      {SEPARATOR}
      <UndoRedoButtons onUndo={onUndo} onRedo={onRedo} canUndo={canUndo} canRedo={canRedo} separator={SEPARATOR} />
      {SEPARATOR}
      <ZoomPercent camera={camera} hostScale={hostScale} onFit={onFit} />
    </div>
  )

  if (inTopBar) return <><InTopBar name="drawing">{drawingTools}</InTopBar><InTopBar name="view">{viewTools}</InTopBar></>
  return (
    <div className="flex items-center gap-1 shrink-0 min-w-0 px-2 py-1.5 border-b border-divider/50">
      {drawingTools}
      <div className="flex-1" />
      {viewTools}
    </div>
  )
}
