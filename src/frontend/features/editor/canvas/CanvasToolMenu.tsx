// The tools a pen with its buttons does not need, behind one menu, and the button that puts the chosen one away.
"use client"

import { CircleDashed, Ellipsis, Eraser, Highlighter, Maximize, PenLine, type LucideIcon } from "lucide-react"
import { ToolButton } from "@/components/ui/ToolbarButtons"
import { ArchitectureMenu, ArchitectureMenuItem } from "@/features/editor/architecture/ArchitectureMenu"
import type { DiagramTool } from "@/features/editor/canvas/diagram/useDiagram"
import type { InkTool } from "@/features/editor/canvas/ink/canvasInk"
import type { Band } from "@/features/editor/canvas/selection/useRubberBand"

/** A tool chosen by hand: of the ink, of the rubber band or of the diagram. */
export type ToolChoice = InkTool | Band["tool"] | DiagramTool

interface ToolEntry {
  tool: ToolChoice
  label: string
  icon: LucideIcon
}

const TOOLS: ToolEntry[] = [
  { tool: "pen", label: "Pen", icon: PenLine },
  { tool: "highlighter", label: "Highlighter", icon: Highlighter },
  { tool: "eraser", label: "Eraser", icon: Eraser },
  { tool: "select", label: "Lasso", icon: CircleDashed },
]

/** Shows nothing while no tool of the menu is chosen. */
export function ActiveToolButton({ tool, onPick }: { tool: ToolChoice | null; onPick: (tool: ToolChoice | null) => void }) {
  const active = TOOLS.find((entry) => entry.tool === tool)
  if (!active) return null
  return <ToolButton icon={active.icon} label={`Put away ${active.label}`} active onClick={() => onPick(null)} />
}

export function CanvasToolMenu({ tool, onPick, onFit }: {
  tool: ToolChoice | null
  onPick: (tool: ToolChoice | null) => void
  onFit: () => void
}) {
  return (
    <ArchitectureMenu
      label="Drawing tools"
      align="right"
      trigger={(open, toggle) => <ToolButton icon={Ellipsis} label="Drawing tools" active={open} aria-expanded={open} aria-haspopup="menu" onClick={toggle} />}
    >
      {(close) => {
        const pick = (next: ToolChoice) => {
          onPick(next === tool ? null : next)
          close()
        }
        return (
          <>
            {TOOLS.map(({ tool: name, label, icon: Icon }) => (
              <ArchitectureMenuItem key={name} checked={name === tool} onClick={() => pick(name)}>
                <Icon aria-hidden className="h-4 w-4" />{label}
              </ArchitectureMenuItem>
            ))}
            <div role="separator" className="mx-2 my-1 border-t border-divider/50" />
            <ArchitectureMenuItem onClick={() => { onFit(); close() }}>
              <Maximize aria-hidden className="h-4 w-4" />Show everything
            </ArchitectureMenuItem>
          </>
        )
      }}
    </ArchitectureMenu>
  )
}
