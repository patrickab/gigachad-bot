// The share link page (`/share#<secret>`): shows the one resource a link grants, full page.
// - Installs the data layer's platform at module load; the secret rides in the fragment, never sent to the page's host
// - Provides the undoable deletions the canvas editor needs, which the main app gets from its own shell
"use client"

import { useEffect, useSyncExternalStore } from "react"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { LazySharedCanvas } from "@/features/editor/canvas/LazyCanvas"
import { useSharedResource } from "@/features/sharing/useSharedResource"
import { configureClient, sharedContentUrl } from "@/lib/client"
import { browserClientPlatform } from "@/lib/clientSetup"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"

// Before any request: every backend read of this page goes through the data layer
configureClient(browserClientPlatform)

const subscribeHash = (onChange: () => void) => {
  window.addEventListener("hashchange", onChange)
  return () => window.removeEventListener("hashchange", onChange)
}

/** A share link, `/share#<secret>`: the one resource it grants, full page. */
export default function SharePage() {
  const secret = useSyncExternalStore(subscribeHash, () => window.location.hash.slice(1), () => null)
  if (secret === null) return null
  return (
    <main className="flex h-dvh flex-col bg-paper">
      <UndoDeleteProvider>
        <SharedResourceView key={secret} secret={secret} />
      </UndoDeleteProvider>
    </main>
  )
}

function SharedResourceView({ secret }: { secret: string }) {
  const resource = useSharedResource(secret)
  useEffect(() => {
    if (resource) document.title = resource.name
  }, [resource])
  if (resource === undefined) return <LoadingPlaceholder size="fill" />
  if (resource === null) return <p className="m-auto text-sm text-ink-faint">This link is invalid or was revoked</p>
  if (resource.view === "canvas") return <LazySharedCanvas secret={secret} />
  // The browser renders the bytes itself (images, PDFs, text), sandboxed by the response's own headers.
  return <iframe title={resource.name} src={sharedContentUrl(secret)} className="min-h-0 flex-1 border-0" />
}
