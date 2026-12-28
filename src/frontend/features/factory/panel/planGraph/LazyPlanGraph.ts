// Loads the plan graph on demand: a static import would put React Flow and libavoid into the factory overview's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyPlanGraph = dynamic(
  () => import("./PlanGraph").then((m) => ({ default: m.PlanGraph })),
  { ssr: false },
)
