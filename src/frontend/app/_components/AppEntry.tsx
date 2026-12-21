// The app as `app/page.tsx` renders it: server-rendered, then hydrated; the desktop app without a server address shows
// the server-address prompt (`features/settings/ServerAddress.tsx`) instead.
// - The prerender knows no platform, so it renders the app; the prompt decision happens on the client
// - Hydrating the app would run its effects, and with them backend requests, before the switch to the prompt: the app
//   sits in a boundary that suspends while no address is chosen, so its server HTML stays dehydrated until replaced
// - The answer never changes while a page lives: choosing an address restarts the app (`desktop_settings_set`, `@/lib/platform`)
// - `next dev` loads `AppEntry.dev.tsx` in this file's place (`next.config.mjs`); it renders this entry in the browser
//   only
"use client"

import { Suspense, use, useSyncExternalStore, type ReactNode } from "react"
import { App } from "./App"
import { ServerAddressPrompt } from "@/features/settings/ServerAddress"
import { platform } from "@/lib/platform"

/** Choosing an address reloads the app, so the answer never changes while a page lives. */
const NEVER_CHANGES = () => () => {}
const NEVER_RESOLVES = new Promise<never>(() => {})

function isServerAddressMissing(): boolean {
  return platform.kind === "desktop" && platform.serverOrigin() === null
}

/** Its children, or a suspension that never ends while the desktop app has no server address. */
function WhenServerAddressChosen({ children }: { children: ReactNode }) {
  if (isServerAddressMissing()) use(NEVER_RESOLVES)
  return children
}

export function AppEntry() {
  const showsPrompt = useSyncExternalStore(NEVER_CHANGES, isServerAddressMissing, () => false)
  if (showsPrompt) return <ServerAddressPrompt />
  return (
    <Suspense>
      <WhenServerAddressChosen>
        <App />
      </WhenServerAddressChosen>
    </Suspense>
  )
}
