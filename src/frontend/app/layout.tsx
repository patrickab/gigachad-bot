// The root layout of every page: fonts, metadata, and the inline head scripts that run before any module.
// It is prerendered into the static export, so nothing here may depend on the request or the platform.
import type { Metadata } from "next"
import type { CSSProperties } from "react"
import localFont from "next/font/local"
import "./globals.css"
import { appPath } from "@/lib/paths"
import { themeStylesheetScript } from "@/lib/clientSetup"
import { HIGHLIGHT_OPACITY } from "@/lib/drawing"
import { startupThemeScript } from "@/lib/theme/startupTheme"
import { phoneStartScript } from "@/lib/settings/phoneStart"
import { SESSIONS_HREF } from "@/features/mobile/routes"

// Latin subsets, self-hosted so that builds never fetch fonts over the network
const outfit = localFont({
  src: "./fonts/Outfit-Variable.woff2",
  variable: "--font-sans",
  display: "swap",
  weight: "300 700",
})

const jetbrainsMono = localFont({
  src: "./fonts/JetBrainsMono-Variable.woff2",
  variable: "--font-mono",
  display: "swap",
  weight: "400 500",
})

const architectsDaughter = localFont({
  src: "./fonts/ArchitectsDaughter-Regular.woff2",
  variable: "--font-handwriting",
  display: "swap",
  weight: "400",
})

// Nerd Font icons in agent output and session titles, fetched only when a page shows such a glyph
const symbolsNerdFont = localFont({
  src: "./fonts/SymbolsNerdFontMono-Regular.woff2",
  variable: "--font-symbols",
  display: "swap",
  preload: false,
  adjustFontFallback: false,
  declarations: [{ prop: "unicode-range", value: "U+E000-F8FF, U+F0000-FFFFD" }],
})

export const metadata: Metadata = {
  title: "GigaChad Bot",
  description: "Personal AI chat interface with branching, web search, and multi-model support",
  icons: appPath("/icons/icon-192.png"),
  openGraph: {
    title: "GigaChad Bot",
    description: "Personal AI chat interface",
    type: "website",
  },
}

// Suppresses the long-press context menu of touch pointers
const NO_TOUCH_CONTEXTMENU_SCRIPT = `
  (function() {
    var touchActive = false
    window.addEventListener('pointerdown', function(e) { touchActive = e.pointerType === 'touch' }, true)
    window.addEventListener('pointerup', function() { touchActive = false }, true)
    window.addEventListener('contextmenu', function(e) { if (touchActive) e.preventDefault() }, true)
  })()
`

// crypto.randomUUID exists only in secure contexts (https, localhost): over plain http the app would crash without it
const RANDOM_UUID_SCRIPT = `
  (function() {
    if (!window.crypto || window.crypto.randomUUID || !window.crypto.getRandomValues) return
    window.crypto.randomUUID = function() {
      var b = window.crypto.getRandomValues(new Uint8Array(16))
      b[6] = (b[6] & 0x0f) | 0x40
      b[8] = (b[8] & 0x3f) | 0x80
      var h = Array.prototype.map.call(b, function(x) { return (x + 0x100).toString(16).slice(1) }).join('')
      return h.slice(0, 8) + '-' + h.slice(8, 12) + '-' + h.slice(12, 16) + '-' + h.slice(16, 20) + '-' + h.slice(20)
    }
  })()
`

// For globals.css, so that ink on screen matches the exported ink
const INK_STYLE = { "--highlight-opacity": HIGHLIGHT_OPACITY } as CSSProperties

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning className={`${outfit.variable} ${jetbrainsMono.variable} ${architectsDaughter.variable} ${symbolsNerdFont.variable}`} style={INK_STYLE}>
      <head>
        {/* First, so a phone leaves for its UI before anything else of this page runs */}
        <script dangerouslySetInnerHTML={{ __html: phoneStartScript(appPath(""), appPath(SESSIONS_HREF)) }} />
        <script dangerouslySetInnerHTML={{ __html: themeStylesheetScript() }} />
        <script dangerouslySetInnerHTML={{ __html: RANDOM_UUID_SCRIPT }} />
        <script dangerouslySetInnerHTML={{ __html: startupThemeScript() }} />
        <script dangerouslySetInnerHTML={{ __html: NO_TOUCH_CONTEXTMENU_SCRIPT }} />
      </head>
      <body spellCheck={false} className="bg-[var(--paper)] text-ink antialiased">
        <a href="#main-content" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-[200] focus:rounded-md focus:bg-surface focus:px-3 focus:py-1 focus:text-ink focus:text-sm">Skip to content</a>
        {children}
      </body>
    </html>
  )
}
