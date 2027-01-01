// The canvas toolbar, shown in the tab's top bar when that has a place for it: add menu, stroke, shapes, screenshot, undo and the menu of the other tools.
"use client"

import type { ReactNode } from "react"
import { Camera } from "lucide-react"
import { SEPARATOR, ToolButton, UndoRedoButtons } from "@/components/ui/ToolbarButtons"
import { InTopBar, useHasTopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import { ShapeTools } from "@/features/editor/canvas/diagram/ShapeTools"
import { StrokeControls, type InkSettings } from "@/features/editor/canvas/ink/InkTools"
import { ActiveToolButton, CanvasToolMenu, type ToolChoice } from "./CanvasToolMenu"

interface CanvasToolbarProps {
  addMenu: ReactNode
  ink: InkSettings
  tool: ToolChoice | null
  onPickTool: (tool: ToolChoice | null) => void
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
  onFit: () => void
}

export function CanvasToolbar({ addMenu, ink, tool, onPickTool, onUndo, onRedo, canUndo, canRedo, onFit }: CanvasToolbarProps) {
  const inTopBar = useHasTopBarSlot("drawing", "view")
  const isCapturing = tool === "screenshot"
  const drawingTools = (
    <div className="flex items-center gap-1 shrink-0 min-w-0 px-1">
      {addMenu}
      {SEPARATOR}
      <StrokeControls ink={ink} />
      {SEPARATOR}
      <ShapeTools tool={tool} onPick={onPickTool} />
      <ToolButton icon={Camera} label="Screenshot" toggle active={isCapturing} onClick={() => onPickTool(isCapturing ? null : "screenshot")} />
      <ActiveToolButton tool={tool} onPick={onPickTool} />
    </div>
  )

  const viewTools = (
    <div className="flex items-center gap-1 shrink-0 px-1">
      <UndoRedoButtons onUndo={onUndo} onRedo={onRedo} canUndo={canUndo} canRedo={canRedo} />
      <CanvasToolMenu tool={tool} onPick={onPickTool} onFit={onFit} />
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
