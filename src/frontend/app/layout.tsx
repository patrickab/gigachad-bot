import type { Metadata } from "next"
import localFont from "next/font/local"
import "./globals.css"
import { appPath } from "@/lib/paths"

// Latin subsets self-hosted from Google Fonts, so builds never fetch fonts over the network.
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

// Nerd Font icons in agent output and session titles. PUA only, fetched when a page shows such a glyph.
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
  description: "Personal AI chat interface with branching, deep research, and multi-model support",
  icons: appPath("/assets/icon.png"),
  openGraph: {
    title: "GigaChad Bot",
    description: "Personal AI chat interface",
    type: "website",
  },
}

// Runs before hydration so the saved theme and glass mode apply without a flash. Default is dark, without glass.
const THEME_SCRIPT = `
  (function() {
    try {
      var stored = localStorage.getItem('theme')
      var theme = stored === 'light' ? 'light' : 'dark'
      document.documentElement.classList.toggle('light', theme === 'light')
      document.documentElement.classList.toggle('glass', localStorage.getItem('glass') === 'on')
    } catch(e) {
      document.documentElement.classList.toggle('light', false)
    }
  })()
`

// Suppress the long-press context menu for touch pointers only, mouse right-click stays.
const NO_TOUCH_CONTEXTMENU_SCRIPT = `
  (function() {
    var touchActive = false
    window.addEventListener('pointerdown', function(e) { touchActive = e.pointerType === 'touch' }, true)
    window.addEventListener('pointerup', function() { touchActive = false }, true)
    window.addEventListener('contextmenu', function(e) { if (touchActive) e.preventDefault() }, true)
  })()
`

// crypto.randomUUID exists only in secure contexts (https, localhost). Over plain http the app would crash, so fill it with getRandomValues, which is cryptographically secure everywhere (RFC 4122 v4).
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

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning className={`${outfit.variable} ${jetbrainsMono.variable} ${architectsDaughter.variable} ${symbolsNerdFont.variable}`}>
      <head>
        {/* The ~/.os color scheme from the backend (the browser calls it directly, like every API), 404 (ignored) without it; overrides the fallback in chat-ui scheme.css */}
        {/* eslint-disable-next-line @next/next/no-css-tags -- runtime file from the backend, not a bundled stylesheet */}
        <link rel="stylesheet" href={`${process.env.NEXT_PUBLIC_API_BASE || "/api"}/theme.css`} />
        <script dangerouslySetInnerHTML={{ __html: RANDOM_UUID_SCRIPT }} />
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
        <script dangerouslySetInnerHTML={{ __html: NO_TOUCH_CONTEXTMENU_SCRIPT }} />
      </head>
      <body spellCheck={false} className="bg-[var(--paper)] text-ink antialiased">
        <a href="#main-content" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-[200] focus:rounded-md focus:bg-surface focus:px-3 focus:py-1 focus:text-ink focus:text-sm">Skip to content</a>
        {children}
      </body>
    </html>
  )
}
