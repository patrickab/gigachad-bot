// The factory's client-only entry points for the app shell: the factory surface (board, task view), a repository's changelog and the floating
// agent window (AgentWindow), each loaded on first render.
// - Trap: the app imports factory code only through here; a static import would pull it into the start page's bundle
"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's bundle.
export const LazyFactorySurface = dynamic(
  () => import("./FactorySurface").then((m) => ({ default: m.FactorySurface })),
  { ssr: false },
)

export const LazyAgentWindow = dynamic(
  () => import("./AgentWindow").then((m) => ({ default: m.AgentWindow })),
  { ssr: false },
)

export const LazyChangelogView = dynamic(
  () => import("./ChangelogView").then((m) => ({ default: m.ChangelogView })),
  { ssr: false },
)
