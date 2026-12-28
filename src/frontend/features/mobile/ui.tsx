// The phone UI's shared parts: sheets, pickers, rows, buttons, fields, notes and the performance marks of screens. Controls are touch targets
// of at least 44 px.
"use client"

import Link from "next/link"
import { useEffect, useId, useRef, useState, useSyncExternalStore, type ReactNode, type PointerEvent } from "react"
import { createPortal } from "react-dom"
import { ChevronDown, ChevronRight, Search, X, type LucideIcon } from "lucide-react"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { liveThread } from "@/lib/client"
import { cancelInteraction, interactionPainted, showSurface, startInteraction, type Surface } from "@/lib/perf"
import { cn } from "@/lib/utils"

const CLOSE_PULL_PX = 90

export const PRIMARY_BUTTON = "button-primary flex min-h-11 items-center justify-center gap-2 rounded-full px-5 text-sm font-medium active:opacity-80 disabled:opacity-40"
export const QUIET_BUTTON = "flex min-h-11 items-center justify-center gap-2 rounded-full border border-divider px-4 text-sm text-ink active:bg-hover disabled:opacity-40"
export const ICON_BUTTON = "flex h-11 w-11 shrink-0 items-center justify-center rounded-full text-ink-subtle active:bg-hover disabled:opacity-40"
// 16 px text: iOS zooms into smaller inputs on focus
export const FIELD = "w-full rounded-xl border border-divider bg-surface px-3.5 py-2.5 text-base text-ink outline-none placeholder:text-ink-faint focus:border-divider-strong"

const CENTRED_NOTE = "px-6 py-10 text-center text-sm text-ink-faint"

const subscribeToNothing = () => () => {}

/** Records what a screen shows, `count` being what it lists; `isReady` once that content is painted. */
export function useShownSurface(surface: Surface, { count, isReady }: { count?: number; isReady: boolean }) {
  useEffect(() => showSurface(surface, count), [surface, count])
  useEffect(() => { if (isReady) interactionPainted("app_load", "ready", { count }) }, [isReady, count])
}

export function useFilePainted(isPainted: boolean, hasFailed = false) {
  useEffect(() => {
    if (hasFailed) cancelInteraction("open_file")
  }, [hasFailed])
  useEffect(() => {
    if (!isPainted) return
    interactionPainted("open_file", "shown")
    interactionPainted("app_load", "ready")
  }, [isPainted])
}

/** Records the opening of a session; call at the tap on its row. */
export function startSessionOpening(threadId: string) {
  const { isLoaded } = liveThread(threadId).store.get()
  startInteraction(isLoaded ? "return_session" : "open_session", { key: threadId })
}

/** Renders `children` in the browser only: phone screens read device storage and abilities in their first render. */
export function BrowserOnly({ children }: { children: ReactNode }) {
  const isBrowser = useSyncExternalStore(subscribeToNothing, () => true, () => false)
  return isBrowser ? children : null
}

export function BottomSheet({ title, isOpen, onClose, children, footer }: {
  title: string
  isOpen: boolean
  onClose: () => void
  children: ReactNode
  /** Stays below the scrolling content. */
  footer?: ReactNode
}) {
  return isOpen ? <OpenSheet title={title} onClose={onClose} footer={footer}>{children}</OpenSheet> : null
}

function OpenSheet({ title, onClose, children, footer }: { title: string; onClose: () => void; children: ReactNode; footer?: ReactNode }) {
  const titleId = useId()
  const sheetRef = useRef<HTMLElement>(null)
  const pullStart = useRef<number | null>(null)
  const [pull, setPull] = useState(0)
  useEscapeLayer(onClose, true)
  useEffect(() => {
    const opener = document.activeElement
    sheetRef.current?.focus()
    return () => { if (opener instanceof HTMLElement) opener.focus({ preventScroll: true }) }
  }, [])

  const startPull = (event: PointerEvent) => {
    if ((event.target as HTMLElement).closest("button")) return
    pullStart.current = event.clientY
    event.currentTarget.setPointerCapture(event.pointerId)
  }
  const movePull = (event: PointerEvent) => {
    if (pullStart.current !== null) setPull(Math.max(0, event.clientY - pullStart.current))
  }
  const endPull = () => {
    pullStart.current = null
    if (pull > CLOSE_PULL_PX) onClose()
    else setPull(0)
  }

  return createPortal(
    <div className="fixed inset-0 z-50 flex flex-col justify-end">
      <div className="absolute inset-0 bg-backdrop transition-opacity duration-150 starting:opacity-0 motion-reduce:transition-none" onClick={onClose} aria-hidden="true" />
      <section
        ref={sheetRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
        style={pull > 0 ? { transform: `translateY(${pull}px)` } : undefined}
        className="relative flex max-h-[85dvh] flex-col rounded-t-3xl border-t border-divider bg-surface text-ink shadow-[var(--shadow-lg)] outline-none transition-[translate] duration-200 ease-out starting:translate-y-full motion-reduce:transition-none"
      >
        <header onPointerDown={startPull} onPointerMove={movePull} onPointerUp={endPull} onPointerCancel={endPull} className="shrink-0 touch-none pt-2">
          <div className="mx-auto h-1 w-9 rounded-full bg-divider-strong" aria-hidden="true" />
          <div className="flex items-center pl-5 pr-2">
            <h2 id={titleId} className="min-w-0 flex-1 truncate text-base font-medium">{title}</h2>
            <button type="button" aria-label="Close" onClick={onClose} className={ICON_BUTTON}><X className="h-5 w-5" aria-hidden="true" /></button>
          </div>
        </header>
        <div className={cn("min-h-0 flex-1 overflow-y-auto overscroll-contain px-2", !footer && "pb-[max(0.75rem,env(safe-area-inset-bottom))]")}>{children}</div>
        {footer && <footer className="shrink-0 px-4 pt-2 pb-[max(0.75rem,env(safe-area-inset-bottom))]">{footer}</footer>}
      </section>
    </div>,
    document.body,
  )
}

export interface RowIssue {
  text: string
  /** A control that settles the issue. */
  action?: ReactNode
}

export function IssueLine({ text, action }: RowIssue) {
  return <div className="flex items-center gap-1 text-xs text-warning"><span className="min-w-0 break-words">{text}</span>
    {/* Positioned: above the press area of a `SheetRow` */}
    {action && <span className="relative shrink-0">{action}</span>}
  </div>
}

// The issues lie beside the button, as a button must not hold their controls; its `after:` press area spans them
export function SheetRow({ icon: Icon, label, detail, isProse = false, issues = [], selected, danger = false, disabled, onClick, trailing }: {
  icon?: LucideIcon
  label: string
  detail?: string
  /** The detail is text to read, not a path: it wraps. */
  isProse?: boolean
  issues?: readonly RowIssue[]
  /** For a choice: whether it is the current one. */
  selected?: boolean
  danger?: boolean
  disabled?: boolean
  onClick: () => void
  trailing?: ReactNode
}) {
  const labelId = useId()
  const issuesId = useId()
  const hasIssues = issues.length > 0
  return <div className={cn("relative rounded-xl has-[>button:active]:bg-hover", selected && "bg-surface-elevated")}>
    <button type="button" aria-labelledby={hasIssues ? `${labelId} ${issuesId}` : undefined} aria-pressed={selected} disabled={disabled} onClick={onClick}
      className={cn("flex min-h-12 w-full items-center gap-3 rounded-xl px-3 py-2 text-left after:absolute after:inset-0 disabled:opacity-40", danger ? "text-danger" : "text-ink")}>
      {Icon && <Icon className={cn("h-5 w-5 shrink-0", !danger && "text-ink-subtle")} aria-hidden="true" />}
      <span id={labelId} className="min-w-0 flex-1">
        <span className="block truncate text-sm">{label}</span>
        {detail && <span className={cn("block text-xs text-ink-faint", isProse ? "line-clamp-3" : "truncate")}>{detail}</span>}
      </span>
      {trailing}
    </button>
    {hasIssues && <div id={issuesId} className="px-3 pb-2">{issues.map((issue) => <IssueLine key={issue.text} {...issue} />)}</div>}
  </div>
}

export interface Choice {
  value: string
  label: string
  detail?: string
  isProse?: boolean
  issues?: readonly RowIssue[]
  disabled?: boolean
}

const SEARCHABLE_COUNT = 8

/** The choices of one setting in a sheet; a pick closes it. */
export function ChoiceSheet({ label, choices, value, isOpen, onChange, onClose }: {
  label: string
  choices: readonly Choice[]
  value: string | null
  isOpen: boolean
  onChange: (value: string) => void
  onClose: () => void
}) {
  const [query, setQuery] = useState("")
  const matching = choices.filter((choice) => `${choice.label} ${choice.detail ?? ""}`.toLowerCase().includes(query.trim().toLowerCase()))
  const close = () => { onClose(); setQuery("") }
  return (
    <BottomSheet title={label} isOpen={isOpen} onClose={close}>
      {choices.length >= SEARCHABLE_COUNT && (
        <div className="sticky top-0 z-10 bg-surface px-2 pb-2"><input type="search" aria-label={`Search ${label.toLowerCase()}`} placeholder="Search" value={query} onChange={(event) => setQuery(event.target.value)} className={FIELD} /></div>
      )}
      {matching.map((choice) => <SheetRow key={choice.value} label={choice.label} detail={choice.detail} isProse={choice.isProse} issues={choice.issues} disabled={choice.disabled} selected={choice.value === value} onClick={() => { onChange(choice.value); close() }} />)}
      {matching.length === 0 && <p className="px-3 py-6 text-center text-sm text-ink-faint">No matches</p>}
    </BottomSheet>
  )
}

/** The choice a whole screen is about, for its header. */
export function HeaderPicker({ label, choices, current, onChange }: { label: string; choices: readonly Choice[]; current: Choice; onChange: (value: string) => void }) {
  const [isOpen, setOpen] = useState(false)
  return <>
    <button type="button" aria-label={`${label}: ${current.label}`} onClick={() => setOpen(true)} className="flex min-h-11 max-w-[50vw] items-center gap-1 rounded-full px-3 text-sm text-ink-subtle active:bg-hover">
      <span className="truncate">{current.label}</span><ChevronDown className="h-4 w-4 shrink-0" aria-hidden="true" />
    </button>
    <ChoiceSheet label={label} choices={choices} value={current.value} isOpen={isOpen} onChange={onChange} onClose={() => setOpen(false)} />
  </>
}

export function LinkRow({ href, onClick, icon: Icon, label, detail, trailing }: {
  href: string
  onClick?: () => void
  icon?: LucideIcon
  label: string
  detail?: ReactNode
  trailing?: ReactNode
}) {
  return (
    <Link href={href} onClick={onClick} className="flex min-h-14 items-center gap-3 px-4 py-2 active:bg-hover">
      {Icon && <Icon className="h-5 w-5 shrink-0 text-ink-subtle" aria-hidden="true" />}
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm text-ink">{label}</span>
        {detail && <span className="block truncate text-xs text-ink-faint">{detail}</span>}
      </span>
      {trailing ?? <ChevronRight className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />}
    </Link>
  )
}

export function SectionHeading({ children, count }: { children: string; count?: number }) {
  return (
    <h2 className="flex items-baseline gap-2 px-4 pb-1.5 pt-5 text-xs font-medium text-ink-subtle">
      {children}
      {count !== undefined && <span className="tabular-nums text-ink-faint">{count}</span>}
    </h2>
  )
}

export function EmptyNote({ children }: { children: ReactNode }) {
  return <p className={CENTRED_NOTE}>{children}</p>
}

/** Why a screen has nothing to show: a failed load, or a link that names nothing. */
export function AlertNote({ children }: { children: ReactNode }) {
  return <p role="alert" className={CENTRED_NOTE}>{children}</p>
}

export function SearchField({ label, placeholder = label, query, onChange, onFocus, className }: {
  label: string
  placeholder?: string
  query: string
  onChange: (query: string) => void
  onFocus?: () => void
  className?: string
}) {
  return (
    <label className={cn("flex items-center gap-2 rounded-full border border-divider bg-surface px-4", className)}>
      <Search className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />
      {/* 16 px text: iOS zooms into smaller inputs on focus */}
      <input type="search" aria-label={label} placeholder={placeholder} value={query} onChange={(event) => onChange(event.target.value)} onFocus={onFocus}
        spellCheck={false} autoCapitalize="off" className="min-h-11 min-w-0 flex-1 bg-transparent text-base text-ink outline-none [&::-webkit-search-cancel-button]:hidden placeholder:text-ink-faint" />
    </label>
  )
}

/** Views or filters side by side; scrolls sideways when they do not fit. */
export function Segments<T extends string>({ label, options, value, onChange, disabled = false, className }: {
  label: string
  options: readonly { value: T; label: string; count?: number }[]
  value: T
  onChange: (value: T) => void
  disabled?: boolean
  className?: string
}) {
  return (
    <div role="group" aria-label={label} className={cn("flex shrink-0 gap-1 overflow-x-auto px-3 [scrollbar-width:none]", className)}>
      {options.map((option) => (
        <button key={option.value} type="button" aria-pressed={option.value === value} disabled={disabled} onClick={() => onChange(option.value)}
          className="group flex min-h-11 shrink-0 items-center disabled:opacity-50">
          <span className={cn("flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-sm transition-colors", option.value === value ? "bg-surface-elevated font-medium text-ink" : "text-ink-subtle group-active:bg-hover")}>
            {option.label}
            {!!option.count && <span className="text-xs tabular-nums text-ink-faint">{option.count}</span>}
          </span>
        </button>
      ))}
    </div>
  )
}
