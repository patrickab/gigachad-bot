// A repository's `factory.yaml` setup form in a window over the page.
"use client"

import { Settings2 } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { baseName } from "@/lib/paths"
import { FactorySetupForm } from "./FactorySetupForm"

interface FactorySetupDialogProps {
  repo: string
  open: boolean
  onClose: () => void
  onSaved: () => void
  /** The quiet button; Cancel when left out. */
  dismiss?: { label: string; run: () => void }
}

export function FactorySetupDialog({ repo, open, onClose, onSaved, dismiss }: FactorySetupDialogProps) {
  return (
    <FloatingWindow open={open} onClose={onClose} icon={Settings2} title={`Set up ${baseName(repo)}`}>
      <div className="flex min-h-0 flex-1 flex-col pt-4">
        <FactorySetupForm repo={repo} onSaved={onSaved} dismiss={dismiss ?? { label: "Cancel", run: onClose }} />
      </div>
    </FloatingWindow>
  )
}
