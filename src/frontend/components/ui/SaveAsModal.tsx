// Dialog asking for one name to save something under. The caller closes it, so a failed save can keep it open with its `error`.
"use client"

import { useState, useRef, type ElementType } from "react"
import { Save } from "lucide-react"
import { cn } from "@/lib/utils"
import { Dialog } from "./Dialog"
import { ErrorText } from "./ErrorText"
import { useResetOnOpen } from "@/hooks/useResetOnChange"

interface SaveAsModalProps {
  open: boolean
  onClose: () => void
  /** Receives the trimmed name; blank names are ignored. */
  onSave: (name: string) => void
  title?: string
  icon?: ElementType
  /** Why the last save failed, shown below the name. */
  error?: string
}

/** Modal with one text input; Enter submits the trimmed value. */
export function SaveAsModal({ open, onClose, onSave, title = "Save Chat", icon = Save, error }: SaveAsModalProps) {
  const [name, setName] = useState("")
  const inputRef = useRef<HTMLInputElement>(null)

  // Start empty on each opening.
  useResetOnOpen(open, () => setName(""))

  return (
    <Dialog open={open} onClose={onClose} icon={icon} title={title} initialFocusRef={inputRef}>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          if (name.trim()) onSave(name.trim())
        }}
        className="px-5 pb-5"
      >
        <input
          ref={inputRef}
          type="text"
          aria-label={title}
          value={name}
          onChange={(e) => setName(e.target.value)}
          className={cn(
            "w-full rounded-lg border border-divider bg-surface/60 px-3 py-2.5 text-sm text-ink placeholder-ink-faint",
            "outline-none transition-all",
            "focus:border-ink-muted"
          )}
          autoComplete="off"
          spellCheck={false}
        />
        <ErrorText className="pt-2">{error}</ErrorText>
      </form>
    </Dialog>
  )
}
