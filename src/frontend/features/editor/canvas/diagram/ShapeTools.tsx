// The toolbar's shapes, unfolded on demand.
"use client"

import { useState } from "react"
import { ArrowUpRight, Circle, Diamond, Shapes, Square, StickyNote, Type, type LucideIcon } from "lucide-react"
import { ToolButton } from "@/components/ui/ToolbarButtons"
import { UnfoldingTools } from "@/components/ui/UnfoldingTools"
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
    <UnfoldingTools icon={Shapes} label="Shapes" isOpen={isOpen} onToggle={toggle}>
      {SHAPES.map(({ tool: name, label, icon }) => (
        <ToolButton key={name} icon={icon} label={label} toggle active={tool === name} onClick={() => onPick(tool === name ? null : name)} />
      ))}
    </UnfoldingTools>
  )
}
