// The app's page: installs the data layer's browser/desktop platform before any request, then renders the app entry.
// - `configureClient` runs at module load, before the first request of any view
"use client"

import { AppEntry } from "@/app/_components/AppEntry"
import { configureClient } from "@/lib/client"
import { browserClientPlatform } from "@/lib/clientSetup"

// Before any request: every backend read of this page goes through the data layer
configureClient(browserClientPlatform)

export default function Home() {
  return <AppEntry />
}
