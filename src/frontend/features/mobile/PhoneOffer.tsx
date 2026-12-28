// A bottom banner offering the phone UI, shown on a phone-sized screen until dismissed.
"use client"

import Link from "next/link"
import { useSyncExternalStore } from "react"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { Smartphone, X } from "lucide-react"
import { SESSIONS_HREF } from "./routes"

const PHONE_QUERY = "(max-width: 767px) and (pointer: coarse)"

function subscribePhoneQuery(onChange: () => void): () => void {
  const query = window.matchMedia(PHONE_QUERY)
  query.addEventListener("change", onChange)
  return () => query.removeEventListener("change", onChange)
}

function isPhoneScreen(): boolean {
  return window.matchMedia(PHONE_QUERY).matches
}

export function PhoneOffer() {
  const isPhone = useSyncExternalStore(subscribePhoneQuery, isPhoneScreen, () => false)
  const [isDismissed, setIsDismissed] = useDeviceSetting(DEVICE_SETTINGS.phoneOfferDismissed)
  if (!isPhone || isDismissed) return null

  function dismiss() {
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
