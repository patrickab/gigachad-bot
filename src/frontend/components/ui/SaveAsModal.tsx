// Dialog asking for one name to save something under. The caller closes it, so a failed save can keep it open with its `error`.
"use client"

import { useState } from "react"
import { Save, type LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"
import { FloatingWindow } from "./FloatingWindow"
import { ErrorText } from "./ErrorText"
import { useResetOnOpen } from "@/hooks/useResetOnChange"

interface SaveAsModalProps {
  open: boolean
  onClose: () => void
  /** Receives the trimmed name; blank names are ignored. */
  onSave: (name: string) => void
  title?: string
  icon?: LucideIcon
  /** Why the last save failed, shown below the name. */
  error?: string
}

/** Modal with one text input; Enter submits the trimmed value. */
export function SaveAsModal({ open, onClose, onSave, title = "Save Chat", icon = Save, error }: SaveAsModalProps) {
  const [name, setName] = useState("")

  // Start empty on each opening.
  useResetOnOpen(open, () => setName(""))

  return (
    <FloatingWindow open={open} variant="dialog" onClose={onClose} icon={icon} title={title}>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          if (name.trim()) onSave(name.trim())
        }}
      >
        <input
          autoFocus
          type="text"
          aria-label={title}
          value={name}
          onChange={(e) => setName(e.target.value)}
          className={cn(
            "w-full rounded-lg border border-divider px-3 py-2.5 text-sm text-ink placeholder-ink-faint",
            "outline-none transition-all",
            "focus:border-divider-strong"
          )}
          autoComplete="off"
          spellCheck={false}
        />
        <ErrorText className="pt-2">{error}</ErrorText>
      </form>
    </FloatingWindow>
  )
}
