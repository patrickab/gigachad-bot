// The app entry under `next dev` (aliased in `next.config.mjs` in place of `AppEntry.tsx`): rendered in the browser only.
// - The dev server compiles the app once, for the browser, not a second time for a server render: less work on every
//   edit, less memory
// - A build never loads this file: the page it prerenders is checked by `next build`
// - It loads `AppEntry.tsx` by its relative path, which the dev alias for `@/app/_components/AppEntry` does not catch;
//   that entry keeps the desktop app's server-address prompt
"use client"

import dynamic from "next/dynamic"

export const AppEntry = dynamic(() => import("./AppEntry").then((module) => module.AppEntry), { ssr: false })
