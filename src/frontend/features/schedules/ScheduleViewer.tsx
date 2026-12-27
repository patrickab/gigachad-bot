"use client"

import dynamic from "next/dynamic"
import type { WorkspaceItem } from "@/contexts/TabContext"
import { useScheduleViewer } from "./ScheduleViewerContext"

// Loaded when the window first opens, like the memory window.
const LazyScheduleWindow = dynamic(() => import("./ScheduleWindow").then((m) => ({ default: m.ScheduleWindow })), { ssr: false })

export function ScheduleViewer({ onOpenItem }: { onOpenItem: (item: WorkspaceItem) => void }) {
  const { isOpen, setOpen } = useScheduleViewer()
  return isOpen ? <LazyScheduleWindow onOpenItem={onOpenItem} onClose={() => setOpen(false)} /> : null
}
