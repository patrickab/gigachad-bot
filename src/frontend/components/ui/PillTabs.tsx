// A row of rounded pill buttons choosing one value: plain buttons or an accessible tab list.

"use client"

import { Fragment, type KeyboardEvent, type PointerEvent, type ReactNode } from "react"
import { X } from "lucide-react"
import { cn } from "@/lib/utils"
import { IconButton } from "./IconButton"

const PILL_CLASS = "rounded-full px-3 py-1 text-[11px] font-medium transition-colors"

interface TabSemantics {
  /** Accessible name of the tablist. */
  label: string
  /** Tab ids are `<idPrefix>-<value>`, so the panel can point back with `aria-labelledby`. */
  idPrefix: string
  /** Id of the panel every tab controls. */
  panelId: string
}

const TAB_KEYS = ["ArrowRight", "ArrowLeft", "Home", "End"]

function focusTabForKey(tablist: HTMLElement, key: string) {
  const enabledTabs = [...tablist.querySelectorAll<HTMLElement>('[role="tab"]:not(:disabled)')]
  const current = enabledTabs.indexOf(document.activeElement as HTMLElement)
  const last = enabledTabs.length - 1
  const target = key === "Home" ? 0
    : key === "End" ? last
    : key === "ArrowRight" ? (current >= last ? 0 : current + 1)
    : (current <= 0 ? last : current - 1)
  enabledTabs[target]?.focus()
}

/**
 * A row of rounded pill buttons choosing one of `options`; an option with `close` gets a close button after its pill.
 * With `tabs` the row is a `tablist` controlling one panel, with the keyboard of the WAI-ARIA tabs pattern: arrows, Home and End select.
 */
export function PillTabs<T extends string>({ options, value, onChange, tabs, className, pillClassName, disabled, quiet = false }: {
  /** `ariaLabel` names an icon-only option; `onPointerDown` starts a drag of the pill, a plain click still selects it. */
  options: readonly { value: T; label: ReactNode; ariaLabel?: string; close?: { label: string; onClick: () => void }; onPointerDown?: (event: PointerEvent<HTMLElement>) => void }[]
  value: T
  onChange: (value: T) => void
  tabs?: TabSemantics
  className?: string
  pillClassName?: string
  disabled?: boolean
  /** Muted text and a soft fill for the selected pill, for forms where many choices sit side by side. */
  quiet?: boolean
}) {
  const hasSelectedOption = options.some((option) => option.value === value)

  function handleTablistKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (!TAB_KEYS.includes(event.key)) return
    event.preventDefault()
    focusTabForKey(event.currentTarget, event.key)
    const focused = document.activeElement
    if (focused instanceof HTMLElement && focused.getAttribute("role") === "tab") focused.click()
  }

  return (
    <div
      role={tabs && "tablist"}
      aria-label={tabs?.label}
      onKeyDown={tabs ? handleTablistKeyDown : undefined}
      className={cn("flex gap-1", className)}
    >
      {options.map((option, index) => {
        const selected = option.value === value
        // Without a selected option the first tab keeps the row reachable by keyboard
        const isTabbable = selected || (!hasSelectedOption && index === 0)
        return (
          <Fragment key={option.value}>
            <button
              type="button"
              aria-label={option.ariaLabel}
              {...tabs ? {
                id: `${tabs.idPrefix}-${option.value}`,
                role: "tab",
                "aria-selected": selected,
                "aria-controls": tabs.panelId,
                tabIndex: isTabbable ? 0 : -1,
              } : { "aria-pressed": selected }}
              disabled={disabled}
              onClick={() => onChange(option.value)}
              onPointerDown={option.onPointerDown}
              className={cn(
                PILL_CLASS,
                pillClassName,
                option.onPointerDown && "touch-none",
                quiet
                  ? selected ? "bg-hover text-ink-muted" : "text-ink-subtle hover:text-ink-muted"
                  : selected ? "bg-surface-elevated text-ink" : "text-ink-muted hover:bg-surface/50 hover:text-ink",
                "disabled:pointer-events-none disabled:opacity-50",
              )}
            >
              {option.label}
            </button>
            {option.close && <IconButton icon={X} label={option.close.label} onClick={option.close.onClick} className="-ml-1 h-6 w-6" />}
          </Fragment>
        )
      })}
    </div>
  )
}
