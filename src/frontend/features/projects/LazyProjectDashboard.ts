"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: the dashboard opens on demand, a static import would put it in the start page's bundle.
export const LazyProjectDashboard = dynamic(
  () => import("./ProjectDashboard").then((m) => ({ default: m.ProjectDashboard })),
  { ssr: false },
)
