// The toolbar's shapes, unfolded on demand, and the switch between hand-drawn and clean diagrams.
"use client"

import { useState } from "react"
import { ArrowUpRight, ChevronRight, Circle, Diamond, Shapes, Square, StickyNote, Type, type LucideIcon } from "lucide-react"
import { ToolButton, toolButton } from "@/components/ui/ToolbarButtons"
import { ViewSwitch } from "@/components/ui/ViewSwitch"
import type { DiagramLook } from "@/lib/domain/diagramGeometry"
import { cn } from "@/lib/utils"
import type { DiagramTool } from "./useDiagram"

const TOOLS: { tool: DiagramTool; label: string; icon: LucideIcon }[] = [
  { tool: "box", label: "Box", icon: Square },
  { tool: "diamond", label: "Decision", icon: Diamond },
  { tool: "ellipse", label: "Ellipse", icon: Circle },
  { tool: "connection", label: "Arrow", icon: ArrowUpRight },
  { tool: "sticky", label: "Sticky note", icon: StickyNote },
  { tool: "text", label: "Text", icon: Type },
]

export function DiagramTools({ tool, onPick }: { tool: DiagramTool | null; onPick: (tool: DiagramTool | null) => void }) {
  const [isOpen, setIsOpen] = useState(false)
  const toggle = () => {
    if (isOpen) onPick(null)
    setIsOpen(!isOpen)
  }
  return (
    <div className="flex items-center gap-1">
      <button type="button" aria-label="Shapes" aria-expanded={isOpen} onClick={toggle} className={cn(toolButton(isOpen), "flex items-center")}>
        <Shapes className="h-4 w-4" />
        <ChevronRight className={cn("-mr-0.5 h-2.5 w-2.5 transition-transform", isOpen && "rotate-180")} />
      </button>
      {isOpen && (
        <div className="motion-expand-in flex items-center gap-1">
          {TOOLS.map(({ tool: name, label, icon }) => (
            <ToolButton key={name} icon={icon} label={label} toggle active={tool === name} onClick={() => onPick(tool === name ? null : name)} />
          ))}
        </div>
      )}
    </div>
  )
}

const LOOKS = [["sketch", "Sketch"], ["clean", "Clean"]] as const satisfies readonly (readonly [DiagramLook, string])[]

export function DiagramLookSwitch({ look, onChange }: { look: DiagramLook; onChange: (look: DiagramLook) => void }) {
  return (
    <ViewSwitch<DiagramLook>
      label="Diagram look"
      value={look}
      onChange={onChange}
      options={LOOKS}
      className="flex shrink-0 rounded-full border border-divider/50 p-0.5 font-sans"
      buttonClass="rounded-full px-2 py-0.5 text-[11px] transition-colors"
      activeClass="bg-hover-strong text-ink"
    />
  )
}
