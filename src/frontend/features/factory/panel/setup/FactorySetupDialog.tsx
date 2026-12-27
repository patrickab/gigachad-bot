// The setup form of a repository over the page: at the first session of a repository without a `factory.yaml`, and from the note of a
// session that got no worktree.
"use client"

import { Settings2 } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { baseName } from "@/lib/paths"
import { FactorySetupForm } from "./FactorySetupForm"

interface FactorySetupDialogProps {
  repo: string
  open: boolean
  /** Escape or a click beside the dialog. */
  onClose: () => void
  onSaved: () => void
  /** Label and action of the quiet button, Cancel without one. */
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
