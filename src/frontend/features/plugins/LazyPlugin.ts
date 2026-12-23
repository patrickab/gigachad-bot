// The plugin tab's entry point for the app shell, loaded on first render so no plugin code is in the start page's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyPluginTab = dynamic(
  () => import("./PluginTab").then((m) => ({ default: m.PluginTab })),
  { ssr: false },
)
