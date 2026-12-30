// Sets up the data layer and the performance recording of the phone UI, as soon as its module loads.
"use client"

import type { ReactNode } from "react"
import { configureClient } from "@/lib/client"
import { browserClientPlatform } from "@/lib/clientSetup"
import { startPageRecording } from "@/lib/perf"
import { useDropLeftoverViewerEntry } from "./thread/ImageViewer"

// At module load, not in an effect: a screen's first request goes out before its parents' effects run
configureClient(browserClientPlatform)
startPageRecording()

export function MobileClient({ children }: { children: ReactNode }) {
  useDropLeftoverViewerEntry()
  return children
}
