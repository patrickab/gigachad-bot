// The layout of the phone UI under `/m`: a phone viewport drawn edge to edge, and what installs `/m` to the home screen.
// Pages render in the browser only; the app without a server address shows the prompt for one instead.
import type { Metadata, Viewport } from "next"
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
  return <BrowserOnly><ServerAddressGate>{children}</ServerAddressGate></BrowserOnly>
}
