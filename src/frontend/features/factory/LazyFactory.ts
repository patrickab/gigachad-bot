// The factory's views, each loaded on first render: a static import would put them into the start page's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyFactorySurface = dynamic(
  () => import("./FactorySurface").then((m) => ({ default: m.FactorySurface })),
  { ssr: false },
)

export const LazyAgentPage = dynamic(
  () => import("./AgentPage").then((m) => ({ default: m.AgentPage })),
  { ssr: false },
)

export const LazyChangelogView = dynamic(
  () => import("./ChangelogView").then((m) => ({ default: m.ChangelogView })),
  { ssr: false },
)
