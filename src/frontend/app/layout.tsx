// The root layout of every page: fonts, metadata, and the inline head scripts that must run before hydration (UUID
// polyfill, saved theme, the backend's theme stylesheet, touch context menu).
// - The head scripts are strings: they cannot import modules, so the stylesheet script takes its constants from
//   `lib/clientSetup.ts` and `lib/platform/desktop.ts` at render time and must keep their rules
// - The layout is prerendered into the static export, so nothing here may depend on the request or the platform
import type { Metadata } from "next"
import type { CSSProperties } from "react"
import localFont from "next/font/local"
import "./globals.css"
import { appPath } from "@/lib/paths"
import { HIGHLIGHT_OPACITY } from "@/lib/drawing"
import { LOCAL_BACKEND_API_BASE, LOOPBACK_HOSTNAMES } from "@/lib/clientSetup"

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
  description: "Personal AI chat interface with branching, web search, and multi-model support",
  icons: appPath("/icons/icon-192.png"),
  openGraph: {
    title: "GigaChad Bot",
    description: "Personal AI chat interface",
    type: "website",
  },
}

// Runs before hydration so the user's theme and glass mode apply without a flash. Default is dark, without glass.
// - Reads the per-user settings cached in the browser (lib/settings/userSettings.ts); the keys before that, on a browser without the cache
const THEME_SCRIPT = `
  (function() {
    try {
      var cached = JSON.parse(localStorage.getItem('user-settings') || 'null')
      var light = cached ? cached.theme === 'light' : localStorage.getItem('theme') === 'light'
      var glass = cached ? cached.glass === true : localStorage.getItem('glass') === 'on'
      document.documentElement.classList.toggle('light', light)
      document.documentElement.classList.toggle('glass', glass)
      var custom = cached && cached.custom_theme && JSON.parse(localStorage.getItem('custom-theme-variables') || 'null')
      if (custom) {
        for (var name in custom.variables) document.documentElement.style.setProperty(name, custom.variables[name])
        document.documentElement.toggleAttribute('data-custom-theme', true)
        document.documentElement.toggleAttribute('data-accent', custom.accent)
      }
    } catch(e) {
      document.documentElement.classList.toggle('light', false)
    }
  })()
`

// The ~/.os color scheme from the backend, overriding the fallback in chat-ui scheme.css; 404 (ignored) without it.
// - Written into the head while it is parsed, so the stylesheet blocks the first paint as a static <link> would
// - The URL follows the API base of `lib/clientSetup.ts`, which no module can answer this early. The desktop check
//   mirrors lib/platform (Tauri injects its globals and the server origin before any page script); without a chosen server it writes
//   nothing, the app shows the server-address prompt
const THEME_STYLESHEET_SCRIPT = `
  (function() {
    var base
    if (window.__TAURI_INTERNALS__) {
      var serverOrigin = window.__GIGACHAD_DESKTOP__ && window.__GIGACHAD_DESKTOP__.serverOrigin
      if (!serverOrigin) return
      base = serverOrigin + '/api'
    } else {
      var configured = ${JSON.stringify(process.env.NEXT_PUBLIC_API_BASE || "")}
      var isLoopback = ${JSON.stringify(LOOPBACK_HOSTNAMES)}.indexOf(location.hostname) >= 0
      base = configured || (isLoopback ? ${JSON.stringify(LOCAL_BACKEND_API_BASE)} : '/api')
    }
    var link = document.createElement('link')
    link.rel = 'stylesheet'
    link.href = base + '/theme.css'
    document.write(link.outerHTML)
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
        <script dangerouslySetInnerHTML={{ __html: THEME_STYLESHEET_SCRIPT }} />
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
