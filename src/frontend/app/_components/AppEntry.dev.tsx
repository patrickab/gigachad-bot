// The app entry under `next dev` (aliased in `next.config.mjs`): browser-only, so every edit compiles the app once, not twice.
"use client"

import dynamic from "next/dynamic"

// Relative: the dev alias would turn the `@/` path back into this file
export const AppEntry = dynamic(() => import("./AppEntry").then((module) => module.AppEntry), { ssr: false })
