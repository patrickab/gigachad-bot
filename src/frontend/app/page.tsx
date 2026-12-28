// The app's page: sets up the data layer and performance recording, then renders the app.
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
