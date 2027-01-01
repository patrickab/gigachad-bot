// The toolbar's shapes, unfolded on demand.
"use client"

import { useState } from "react"
import { ArrowUpRight, ChevronRight, Circle, Diamond, Shapes, Square, StickyNote, Type, type LucideIcon } from "lucide-react"
import { ToolButton, toolButton } from "@/components/ui/ToolbarButtons"
import { cn } from "@/lib/utils"
import type { DiagramTool } from "./useDiagram"

const SHAPES: { tool: DiagramTool; label: string; icon: LucideIcon }[] = [
  { tool: "box", label: "Box", icon: Square },
  { tool: "diamond", label: "Decision", icon: Diamond },
  { tool: "ellipse", label: "Ellipse", icon: Circle },
  { tool: "connection", label: "Arrow", icon: ArrowUpRight },
  { tool: "sticky", label: "Sticky note", icon: StickyNote },
  { tool: "text", label: "Text", icon: Type },
]

/** Folding the shapes in puts the chosen one away. */
export function ShapeTools({ tool, onPick }: { tool: string | null; onPick: (tool: DiagramTool | null) => void }) {
  const [isOpen, setIsOpen] = useState(false)
  const hasChosenShape = SHAPES.some((shape) => shape.tool === tool)
  const toggle = () => {
    if (isOpen && hasChosenShape) onPick(null)
    setIsOpen(!isOpen)
  }
  return (
    <>
      <button type="button" aria-label="Shapes" aria-expanded={isOpen} onClick={toggle} className={cn(toolButton(isOpen), "flex items-center")}>
        <Shapes className="h-4 w-4" />
        <ChevronRight className={cn("-mr-0.5 h-2.5 w-2.5 transition-transform", isOpen && "rotate-180")} />
      </button>
      {isOpen && (
        <div className="motion-expand-in flex items-center gap-1">
          {SHAPES.map(({ tool: name, label, icon }) => (
            <ToolButton key={name} icon={icon} label={label} toggle active={tool === name} onClick={() => onPick(tool === name ? null : name)} />
          ))}
        </div>
      )}
    </>
  )
}
