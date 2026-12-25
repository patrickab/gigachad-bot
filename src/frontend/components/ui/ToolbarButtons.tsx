// Generic icon toolbar parts: separator, tool button, undo and redo.
"use client"

import type { ButtonHTMLAttributes, ReactNode } from "react"
import { Redo2, Undo2, type LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"

export const SEPARATOR = <div className="w-px h-4 bg-divider/50 mx-0.5" />

export const toolButton = (active: boolean) => cn("rounded-full p-1.5 transition-colors", active ? "text-ink bg-hover" : "text-ink-subtle hover:text-ink hover:bg-hover")

/** Icon-only toolbar button. `active` styles it as the selected tool, `toggle` also reports that as aria-pressed. */
export function ToolButton({ icon: Icon, label, active = false, toggle = false, ...props }: {
  icon: LucideIcon
  label: string
  active?: boolean
  toggle?: boolean
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label" | "aria-pressed" | "className" | "children">) {
  return (
    <button type="button" aria-label={label} aria-pressed={toggle ? active : undefined} className={toolButton(active)} {...props}>
      <Icon className="h-4 w-4" />
    </button>
  )
}

/** Undo and Redo, with `separator` between them. */
export function UndoRedoButtons({ onUndo, onRedo, canUndo, canRedo, separator }: {
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
  separator?: ReactNode
}) {
  const historyButton = (label: string, Icon: LucideIcon, onClick: () => void, enabled: boolean) => (
    <button aria-label={label} onClick={onClick} disabled={!enabled} className="rounded-full p-1.5 text-ink-subtle hover:text-ink hover:bg-hover disabled:opacity-30 transition-colors">
      <Icon className="h-4 w-4" />
    </button>
  )
  return <>{historyButton("Undo", Undo2, onUndo, canUndo)}{separator}{historyButton("Redo", Redo2, onRedo, canRedo)}</>
}
