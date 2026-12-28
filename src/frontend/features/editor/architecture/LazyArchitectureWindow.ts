// Loads the architecture window on demand, which keeps React Flow and libavoid out of every importer's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyArchitectureWindow = dynamic(
  () => import("./ArchitectureWindow").then((m) => ({ default: m.ArchitectureWindow })),
  { ssr: false },
)
