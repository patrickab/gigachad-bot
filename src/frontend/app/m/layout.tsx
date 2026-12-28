// The layout of the phone UI under `/m`: an edge-to-edge phone viewport, installable to the home screen. Its pages render in
// the browser only, and ask for the server address first where the app has none.
// - No service worker on purpose: the export changes with every deploy and a cache would serve stale code
import type { Metadata, Viewport } from "next"
import { MobileClient } from "@/features/mobile/MobileClient"
import { BrowserOnly } from "@/features/mobile/ui"
import { ServerAddressGate } from "@/features/settings/ServerAddress"
import type { ReactNode } from "react"
import { DARK_PAPER_HEX } from "@/lib/palette"
import { appPath } from "@/lib/paths"

export const metadata: Metadata = {
  manifest: appPath("/manifest.webmanifest"),
  appleWebApp: { capable: true, title: "GigaChad", statusBarStyle: "black-translucent" },
  // Replaces the root layout's icons, so it repeats the favicon
  icons: {
    icon: appPath("/icons/icon-192.png"),
    apple: appPath("/icons/apple-touch-icon.png"),
  },
}

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: DARK_PAPER_HEX,
}

export default function MobileLayout({ children }: { children: ReactNode }) {
  return <MobileClient><BrowserOnly><ServerAddressGate>{children}</ServerAddressGate></BrowserOnly></MobileClient>
}
