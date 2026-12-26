// The layout of the phone UI under `/m` (contract mobile-ui): a phone viewport drawn edge to edge (`viewport-fit=cover`),
// so `MobileScreen` pads with the safe-area insets itself, plus what installs `/m` to the home screen.
// - The data layer is configured by `features/mobile/MobileScreen`, which every `/m` page renders
// - Install: `public/manifest.webmanifest` (its URLs are relative, so they resolve under any base path), the iOS
//   home-screen meta and the touch icon. No service worker on purpose: the export changes with every deploy and a cache
//   would serve stale code
// - Every page renders in the browser only (`BrowserOnly`): the prerendered page knows neither the device nor its storage
// - The Android app opens here: without a server address it shows the prompt for one instead of a page
// - `icons` here replaces the root layout's, so it repeats the favicon
// - Theme colour is the dark `--paper` (`packages/chat-ui/src/palette.css`) as hex; keep it equal to the manifest's
import type { Metadata, Viewport } from "next"
import { BrowserOnly } from "@/features/mobile/ui"
import { ServerAddressGate } from "@/features/settings/ServerAddress"
import type { ReactNode } from "react"
import { appPath } from "@/lib/paths"

const PAPER_DARK_HEX = "#030201"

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
  return <BrowserOnly><ServerAddressGate>{children}</ServerAddressGate></BrowserOnly>
}
