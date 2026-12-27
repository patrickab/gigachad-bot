// The app's page: installs the data layer's browser/desktop platform before any request, then renders the app entry.
// - `configureClient` runs at module load, before the first request of any view
// - Turns performance recording on (`lib/perf`), after the data layer is set up
// - `FindBar` is the page's Ctrl+F
// - `PhoneOffer` renders nothing at desktop sizes, so the desktop page is unchanged there
"use client"

import { AppEntry } from "@/app/_components/AppEntry"
import { configureClient } from "@/lib/client"
import { browserClientPlatform } from "@/lib/clientSetup"
import { FindBar } from "@/components/ui/FindBar"
import { startPageRecording } from "@/lib/perf"
import { PhoneOffer } from "@/features/mobile/PhoneOffer"

// Before any request: every backend read of this page goes through the data layer
configureClient(browserClientPlatform)
startPageRecording()

export default function Home() {
  return (
    <>
      <AppEntry />
      <PhoneOffer />
      <FindBar />
    </>
  )
}
