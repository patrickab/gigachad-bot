// Loads the project dashboard on demand, so it stays out of the start page's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyProjectDashboard = dynamic(
  () => import("./ProjectDashboard").then((m) => ({ default: m.ProjectDashboard })),
  { ssr: false },
)
