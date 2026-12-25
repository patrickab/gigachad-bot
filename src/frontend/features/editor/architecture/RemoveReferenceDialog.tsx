// The question after removing elements from a saved view: should they leave the model too?
"use client"

import { useRef } from "react"
import { createPortal } from "react-dom"
import { Trash2 } from "lucide-react"
import { Dialog } from "@/components/ui/Dialog"
import type { ArchitectureElement } from "@/lib/domain/architecture"
import { ArchitectureButton } from "./ArchitectureMenu"

/** Asks whether elements just removed from a saved view should leave the model too; Enter and Escape come from `useRemoveFromViewOffer`. */
export function RemoveReferenceDialog({ elements, onAnswer }: {
  elements: ArchitectureElement[]
  onAnswer: (remove: boolean) => void
}) {
  const answersRef = useRef<HTMLDivElement>(null)
  const files = [...new Set(elements.map((element) => element.file ?? "the model"))].join(", ")
  const keep = () => onAnswer(false)
  return createPortal(
    // Portaled: the window sits inside the canvas's transform, which would confine a fixed overlay.
    <div role="alertdialog" aria-modal="true" aria-label="Remove reference">
      <Dialog open onClose={keep} icon={Trash2} title={<span className="min-w-0 break-words">Remove reference from {files}?</span>} initialFocusRef={answersRef}>
        <div ref={answersRef} tabIndex={-1} className="flex justify-end gap-2 px-5 pb-5 outline-none">
          <ArchitectureButton label="Keep" className="px-3" onClick={keep} />
          <ArchitectureButton label="Remove" raised className="text-danger hover:text-danger" onClick={() => onAnswer(true)} />
        </div>
      </Dialog>
    </div>,
    document.body,
  )
}
