// The question after removing elements from a saved view: should they leave the model too?
"use client"

import { Trash2 } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import type { ArchitectureElement } from "@/lib/domain/architecture"
import { ArchitectureButton } from "./ArchitectureMenu"

/** Asks whether elements just removed from a saved view should leave the model too; Enter and Escape come from `useRemoveFromViewOffer`. */
export function RemoveReferenceDialog({ elements, onAnswer }: {
  elements: ArchitectureElement[]
  onAnswer: (remove: boolean) => void
}) {
  const files = [...new Set(elements.map((element) => element.file ?? "the model"))].join(", ")
  const keep = () => onAnswer(false)
  return (
    <FloatingWindow variant="dialog" alert onClose={keep} icon={Trash2} title={`Remove reference from ${files}?`}>
      <div className="flex justify-end gap-2">
        <ArchitectureButton label="Keep" className="px-3" onClick={keep} />
        <ArchitectureButton label="Remove" raised className="text-danger hover:text-danger" onClick={() => onAnswer(true)} />
      </div>
    </FloatingWindow>
  )
}
