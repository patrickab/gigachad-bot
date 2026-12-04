"use client"

import dynamic from "next/dynamic"
import { useMemoryViewer } from "@/features/memory/MemoryViewerContext"

// Loaded when the window first opens: a static import would put the memory browser in the start page's bundle.
const LazyMemoryWindow = dynamic(
  () => import("./MemoryWindow").then((m) => ({ default: m.MemoryWindow })),
  { ssr: false },
)

export function MemoryViewer() {
  const { isOpen, closeMemoryViewer } = useMemoryViewer()
  return isOpen ? <LazyMemoryWindow onClose={closeMemoryViewer} /> : null
}
