// Opening what a phone session shows (widgets, files, its app preview) above the chat, and the card that does it in the transcript.
// - The open one is the `show` parameter of the thread's address in an entry of its own: the phone's back gesture closes it, and a
//   reload keeps it. The page stays the same, so the chat below keeps its place and draft
// - A new version never opens by itself: it would cover what the user is typing
"use client"

import { useSearchParams } from "next/navigation"
import { createContext, use, useCallback, useRef } from "react"
import { ChevronRight, FileText, PanelsTopLeft } from "lucide-react"
import { dropQueryParam } from "../screenTrail"

const SHOW_PARAM = "show"

export type Shown = { kind: "widget"; id: string } | { kind: "file"; id: string } | { kind: "preview" }

const KINDS = ["widget", "file"] as const

function shownOf(value: string | null): Shown | null {
  if (value === "preview") return { kind: "preview" }
  const kind = KINDS.find((candidate) => value?.startsWith(`${candidate}:`))
  return value && kind ? { kind, id: value.slice(kind.length + 1) } : null
}

/** What the thread's address shows above the chat, and how to open and close it. */
export function useShown(): { shown: Shown | null; open: (shown: Shown) => void; close: () => void } {
  const shown = shownOf(useSearchParams().get(SHOW_PARAM))
  // Whether the entry below the open one is this chat; after a reload it may be any page
  const isOwnEntryRef = useRef(false)
  const open = useCallback((next: Shown) => {
    const address = new URL(window.location.href)
    address.searchParams.set(SHOW_PARAM, next.kind === "preview" ? next.kind : `${next.kind}:${next.id}`)
    window.history.pushState(null, "", address)
    isOwnEntryRef.current = true
  }, [])
  const close = useCallback(() => {
    if (isOwnEntryRef.current) window.history.back()
    else dropQueryParam(SHOW_PARAM)
    isOwnEntryRef.current = false
  }, [])
  return { shown, open, close }
}

/** Opens a shown widget or file; null for a transcript that is only read. */
export const OpenShownContext = createContext<((shown: Shown) => void) | null>(null)

const CARDS = { widget: { icon: PanelsTopLeft, label: "Widget" }, file: { icon: FileText, label: "File" } } as const

export function ShownCard({ kind, id, title }: { kind: "widget" | "file"; id: string; title: string }) {
  const open = use(OpenShownContext)
  const { icon: Icon, label } = CARDS[kind]
  return (
    <button type="button" disabled={!open} onClick={() => open?.({ kind, id })}
      className="flex min-h-14 w-full items-center gap-3 rounded-2xl border border-divider bg-surface px-3.5 py-2 text-left enabled:active:bg-hover">
      <Icon className="h-5 w-5 shrink-0 text-ink-subtle" aria-hidden="true" />
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm text-ink">{title}</span>
        <span className="block text-xs text-ink-faint">{label}</span>
      </span>
      {open && <ChevronRight className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />}
    </button>
  )
}
