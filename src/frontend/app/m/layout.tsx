// The layout of the phone UI under `/m`: an edge-to-edge phone viewport, installable to the home screen. Its pages render in
// the browser only, and ask for the server address first where the app has none.
// - No service worker on purpose: the export changes with every deploy and a cache would serve stale code
// - Theme colour is the dark `--paper` (`packages/chat-ui/src/palette.css`) as hex; keep it equal to the manifest's
import type { Metadata, Viewport } from "next"
import { MobileClient } from "@/features/mobile/MobileClient"
import { BrowserOnly } from "@/features/mobile/ui"
import { ServerAddressGate } from "@/features/settings/ServerAddress"
import type { ReactNode } from "react"
import { appPath } from "@/lib/paths"

const PAPER_DARK_HEX = "#030201"

// `icons` here replaces the root layout's, so it repeats the favicon
export const metadata: Metadata = {
  manifest: appPath("/manifest.webmanifest"),
  appleWebApp: { capable: true, title: "GigaChad", statusBarStyle: "black-translucent" },
  icons: {
    icon: appPath("/icons/icon-192.png"),
    apple: appPath("/icons/apple-touch-icon.png"),
  },
}

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: PAPER_DARK_HEX,
}

export default function MobileLayout({ children }: { children: ReactNode }) {
  return <MobileClient><BrowserOnly><ServerAddressGate>{children}</ServerAddressGate></BrowserOnly></MobileClient>
}
