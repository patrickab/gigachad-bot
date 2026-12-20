// The desktop root page's offer of the phone UI: a bottom banner linking to `/m`, shown only on a phone-sized screen
// (narrow viewport with a coarse pointer) until dismissed; the dismiss is remembered in `localStorage`.
// - Renders nothing at desktop sizes and in the prerendered export (the media query's server snapshot is false), so the
//   root page stays as it was there
"use client"

import Link from "next/link"
import { useState, useSyncExternalStore } from "react"
import { Smartphone, X } from "lucide-react"
import { SESSIONS_HREF } from "./routes"

const PHONE_QUERY = "(max-width: 767px) and (pointer: coarse)"
const DISMISSED_STORAGE_KEY = "phone-offer-dismissed"

function subscribePhoneQuery(onChange: () => void): () => void {
  const query = window.matchMedia(PHONE_QUERY)
  query.addEventListener("change", onChange)
  return () => query.removeEventListener("change", onChange)
}

function isPhoneScreen(): boolean {
  return window.matchMedia(PHONE_QUERY).matches
}

function wasDismissed(): boolean {
  return typeof window !== "undefined" && localStorage.getItem(DISMISSED_STORAGE_KEY) === "1"
}

/** Banner offering the phone UI on phone-sized screens, until dismissed. */
export function PhoneOffer() {
  const isPhone = useSyncExternalStore(subscribePhoneQuery, isPhoneScreen, () => false)
  const [isDismissed, setIsDismissed] = useState(wasDismissed)
  if (!isPhone || isDismissed) return null

  function dismiss() {
    localStorage.setItem(DISMISSED_STORAGE_KEY, "1")
    setIsDismissed(true)
  }

  return (
    <div
      role="dialog"
      aria-label="Phone UI"
      className="fixed inset-x-0 bottom-0 z-[var(--z-dialog)] flex items-center gap-2 border-t border-divider bg-surface-elevated pb-[env(safe-area-inset-bottom)] pl-[max(0.75rem,env(safe-area-inset-left))] pr-[env(safe-area-inset-right)] text-ink"
    >
      <Smartphone className="h-5 w-5 shrink-0 text-ink-subtle" aria-hidden="true" />
      <span className="min-w-0 flex-1 text-sm">This screen has a phone layout.</span>
      <Link href={SESSIONS_HREF} className="flex h-11 shrink-0 items-center rounded-md px-3 text-sm font-medium text-ink active:bg-hover">
        Open phone UI
      </Link>
      <button type="button" aria-label="Dismiss" onClick={dismiss} className="flex h-11 w-11 shrink-0 items-center justify-center rounded-md text-ink-subtle active:bg-hover">
        <X className="h-5 w-5" aria-hidden="true" />
      </button>
    </div>
  )
}
