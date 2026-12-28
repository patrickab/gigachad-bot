// Dialog asking for one name to save something under. Saving leaves it open: the caller closes it or shows an `error`.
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
  /** Receives the trimmed name, never a blank one. */
  onSave: (name: string) => void
  title?: string
  icon?: LucideIcon
  /** Why the last save failed, shown below the name. */
  error?: string
}

export function SaveAsModal({ open, onClose, onSave, title = "Save Chat", icon = Save, error }: SaveAsModalProps) {
  const [name, setName] = useState("")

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
