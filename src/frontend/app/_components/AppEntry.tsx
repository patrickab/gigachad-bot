// The app's entry: the app, or in a desktop app without a server address the prompt for one.
"use client"

import { Suspense, use, useSyncExternalStore, type ReactNode } from "react"
import { App } from "./App"
import { isServerAddressMissing, ServerAddressPrompt } from "@/features/settings/ServerAddress"

// Choosing an address restarts the app, so the answer never changes while a page lives
const NEVER_CHANGES = () => () => {}
const NEVER_RESOLVES = new Promise<never>(() => {})

// Hydrating the app would run its effects, and so backend requests, before the prompt replaces it: suspending keeps its
// server HTML dehydrated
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
