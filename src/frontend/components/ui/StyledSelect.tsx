<<<<<<< 72811ed0106e1ac2e86c9e9bf08d1dfbc4ac9a0d
// The app's select list: a trigger, boxed or as plain text, and the list of options under it.
// Escape inside its box closes an open list and reaches nothing around it (components/ui/MenuPopover.tsx).
=======
// The app's own dropdown select, as a boxed form field or as plain inline text.
// - An open list is an escape layer (hooks/useEscapeLayer.ts): Escape closes it and nothing around it, e.g. its dialog
// - The list is no portal, so a clipping ancestor cuts it off
>>>>>>> de0128199121e055d945f1afde7457d91657df8f
"use client"

import { Check, ChevronDown } from "lucide-react"
import { useRef, useState } from "react"
<<<<<<< 72811ed0106e1ac2e86c9e9bf08d1dfbc4ac9a0d
import { closeMenuOnEscape } from "@/components/ui/MenuPopover"
import { useEventListener } from "@/hooks/useEventListener"
=======
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
>>>>>>> de0128199121e055d945f1afde7457d91657df8f
import { useOutsidePress } from "@/hooks/useOutsidePress"
import { cn } from "@/lib/utils"

interface StyledSelectProps {
  options: { value: string; label: string }[]
  value: string
  onChange: (value: string) => void
  ariaLabel?: string
  /** "inline": the trigger is plain text styled by `className` (e.g. a label on a diagram node), and the list grows to fit. */
  variant?: "box" | "inline"
  className?: string
  disabled?: boolean
  /** A box trigger in muted text, for forms of many selects side by side. */
  quiet?: boolean
}

/** Custom listbox with arrow, Home, and End key navigation. Arrows change the value directly, so the list need not be open. */
export function StyledSelect({ options, value, onChange, ariaLabel = "Select option", variant = "box", className, disabled = false, quiet = false }: StyledSelectProps) {
  const inline = variant === "inline"
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  const selected = options.find((option) => option.value === value)
  const close = () => setOpen(false)
  useOutsidePress(ref, close, { active: open })
  useEscapeLayer(close, open && !disabled)

  const closeToTrigger = () => {
    ref.current?.querySelector("button")?.focus()
    close()
  }

  const select = (next: string) => { onChange(next); setOpen(false) }
  const move = (direction: 1 | -1) => {
    if (options.length === 0) return
    const index = Math.max(0, options.findIndex((option) => option.value === value))
    select(options[(index + direction + options.length) % options.length].value)
  }

  const toggle = () => setOpen((current) => !current)
  const keyActions: Record<string, () => void> = {
    ArrowDown: () => open ? move(1) : setOpen(true),
    ArrowUp: () => open ? move(-1) : setOpen(true),
    ...options.length > 0 && { Home: () => select(options[0].value), End: () => select(options[options.length - 1].value) },
    Enter: toggle,
    " ": toggle,
  }

  return <div ref={ref} className={cn("relative", inline && "inline-block")} onKeyDown={open ? (event) => closeMenuOnEscape(event, closeToTrigger) : undefined}>
    <button type="button" aria-label={ariaLabel} aria-haspopup="listbox" aria-expanded={open} disabled={disabled} onClick={toggle} onKeyDown={(event) => {
      const action = keyActions[event.key]
      if (!action || disabled) return
      event.preventDefault()
      action()
    }} className={inline
      ? cn("cursor-pointer border-0 bg-transparent p-0 focus:outline-none", className)
      : cn("flex w-full items-center gap-2 rounded-lg border border-divider bg-paper px-2.5 py-2 text-left text-xs shadow-[var(--inner-highlight)] transition-colors hover:bg-surface-elevated focus:outline-none focus-visible:border-divider-strong disabled:pointer-events-none disabled:opacity-40", quiet ? "text-ink-muted hover:text-ink" : "text-ink")}>
      {inline ? selected?.label ?? value : <>
        <span className="min-w-0 flex-1 truncate">{selected?.label ?? value}</span>
        <ChevronDown className={cn("h-3.5 w-3.5 shrink-0 text-ink-subtle transition-transform", open && "rotate-180")} />
      </>}
    </button>
    {open && !disabled && <div role="listbox" aria-label={ariaLabel} className={cn("absolute z-50 mt-1 max-h-52 overflow-y-auto rounded-xl bg-surface p-1 shadow-[var(--shadow-lg),var(--inner-highlight)]", inline ? "left-0 w-max" : "w-full")}>
      {options.map((option) => <button key={option.value} type="button" role="option" aria-selected={option.value === value} onClick={() => select(option.value)} className={cn("flex w-full items-center gap-2 rounded-md text-left transition-colors", inline ? "px-2 py-1 text-[11px]" : "px-2 py-1.5 text-xs", option.value === value ? "bg-surface-elevated text-ink" : "text-ink-muted hover:bg-surface-elevated hover:text-ink")}>
        <span className="min-w-0 flex-1 truncate">{option.label}</span>
        {option.value === value && <Check className={cn("shrink-0", inline ? "h-3 w-3" : "h-3.5 w-3.5")} />}
      </button>)}
    </div>}
  </div>
}
