// The share link page (`/share#<secret>`): shows the one resource a link grants, full page.
// The secret stays in the fragment, which the browser never sends to the page's host.
"use client"

import { useEffect, useState, useSyncExternalStore } from "react"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { LazySharedCanvas } from "@/features/editor/canvas/LazyCanvas"
import { useSharedResource } from "@/features/sharing/useSharedResource"
import { configureClient, sharedContentUrl } from "@/lib/client"
import { browserClientPlatform } from "@/lib/clientSetup"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"

// Before any request: every backend read of this page goes through the data layer
configureClient(browserClientPlatform)

const subscribeHash = (onChange: () => void) => {
  window.addEventListener("hashchange", onChange)
  return () => window.removeEventListener("hashchange", onChange)
}

export default function SharePage() {
  const secret = useSyncExternalStore(subscribeHash, () => window.location.hash.slice(1), () => null)
  const [retryCount, setRetryCount] = useState(0)
  if (secret === null) return null
  return (
    <main className="flex h-dvh flex-col bg-paper">
      <UndoDeleteProvider>
        <SharedResourceView key={`${secret} ${retryCount}`} secret={secret} onRetry={() => setRetryCount(retryCount + 1)} />
      </UndoDeleteProvider>
    </main>
  )
}

function SharedResourceView({ secret, onRetry }: { secret: string; onRetry: () => void }) {
  const { resource, hasFailed } = useSharedResource(secret)
  useEffect(() => {
    if (resource) document.title = resource.name
  }, [resource])
  if (hasFailed) return <div className="m-auto"><LoadFailure message="Could not load this link" onRetry={onRetry} /></div>
  if (resource === undefined) return <LoadingPlaceholder size="fill" />
  if (resource === null) return <p className="m-auto text-sm text-ink-faint">This link is invalid or was revoked</p>
  if (resource.view === "canvas") return <LazySharedCanvas secret={secret} />
  // The browser renders the bytes itself, sandboxed by the response's own headers
  return <iframe title={resource.name} src={sharedContentUrl(secret)} className="min-h-0 flex-1 border-0" />
}
