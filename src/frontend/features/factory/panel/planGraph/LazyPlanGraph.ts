// The plan graph's client-only entry point, loaded on first render.
// - Trap: the factory overview imports the graph only through here; a static import would put React Flow and libavoid into its bundle
"use client"

import dynamic from "next/dynamic"

export const LazyPlanGraph = dynamic(
  () => import("./PlanGraph").then((m) => ({ default: m.PlanGraph })),
  { ssr: false },
)
