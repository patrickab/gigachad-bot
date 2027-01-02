// The choice between desktop and phone UI on a phone: a bottom banner offering the phone UI until dismissed, and the
// phone UI's link back. Following the banner stores the choice, following the link clears it.
"use client"

import Link from "next/link"
import { useSyncExternalStore } from "react"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { Monitor, Smartphone, X } from "lucide-react"
import { appPath } from "@/lib/paths"
import { PHONE_QUERY } from "@/lib/settings/phoneStart"
import { SESSIONS_HREF } from "./routes"
import { ICON_BUTTON } from "./ui"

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
  const [, setIsPhoneUiChosen] = useDeviceSetting(DEVICE_SETTINGS.phoneUiChosen)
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
      <Link href={SESSIONS_HREF} onClick={() => setIsPhoneUiChosen(true)} className="flex h-11 shrink-0 items-center rounded-md px-3 text-sm font-medium text-ink active:bg-hover">
        Open phone UI
      </Link>
      <button type="button" aria-label="Dismiss" onClick={dismiss} className={ICON_BUTTON}>
        <X className="h-5 w-5" aria-hidden="true" />
      </button>
    </div>
  )
}

/** Shown while the phone UI is the stored choice. */
export function DesktopUiLink() {
  const [isPhoneUiChosen, setIsPhoneUiChosen] = useDeviceSetting(DEVICE_SETTINGS.phoneUiChosen)
  if (!isPhoneUiChosen) return null
  // A full load, as the desktop page sets up its own data layer
  return (
    <a href={appPath("/")} onClick={() => setIsPhoneUiChosen(false)} aria-label="Desktop UI" title="Desktop UI" className={ICON_BUTTON}>
      <Monitor className="h-5 w-5" aria-hidden="true" />
    </a>
  )
}
