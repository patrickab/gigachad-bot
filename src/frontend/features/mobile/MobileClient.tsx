// Sets up the data layer and the performance recording of the phone UI, as soon as its module loads.
// In the app it also raises system notifications about the user's sessions.
"use client"

import { useEffect, type ReactNode } from "react"
import { isServerAddressMissing } from "@/features/settings/ServerAddress"
import { configureClient } from "@/lib/client"
import { browserClientPlatform } from "@/lib/clientSetup"
import { startPageRecording } from "@/lib/perf"
import { platform } from "@/lib/platform"
import { threadOfAddress } from "./routes"
import { useDropLeftoverViewerEntry } from "./thread/ImageViewer"

// At module load, not in an effect: a screen's first request goes out before its parents' effects run
configureClient(browserClientPlatform)
startPageRecording()

// Not in phone browsers: Chrome on Android refuses `new Notification` from a page
function useSessionNotifications() {
  useEffect(() => {
    if (platform.kind !== "desktop" || isServerAddressMissing()) return
    const started = import("@/features/threads/notifications").then(({ startPiNotifications }) => startPiNotifications({
      activeThread: () => threadOfAddress(window.location),
      titleOf: () => null,
      // Runs on a notification click, which the app never reports
      open: () => {},
    }))
    return () => { void started.then((stop) => stop()) }
  }, [])
}

export function MobileClient({ children }: { children: ReactNode }) {
  useDropLeftoverViewerEntry()
  useSessionNotifications()
  return children
}
