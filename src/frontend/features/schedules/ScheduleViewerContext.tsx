"use client"

import { createContext, useMemo, useState, type ReactNode } from "react"
import { useRequiredContext } from "@/hooks/useRequiredContext"

interface ScheduleViewerContextState {
  isOpen: boolean
  setOpen: (isOpen: boolean) => void
}

const ScheduleViewerContext = createContext<ScheduleViewerContextState | null>(null)

export function useScheduleViewer(): ScheduleViewerContextState {
  return useRequiredContext(ScheduleViewerContext, "useScheduleViewer must be used within ScheduleViewerProvider")
}

/** Owns whether the scheduled tasks' window is open. */
export function ScheduleViewerProvider({ children }: { children: ReactNode }) {
  const [isOpen, setOpen] = useState(false)
  const value = useMemo(() => ({ isOpen, setOpen }), [isOpen])
  return <ScheduleViewerContext.Provider value={value}>{children}</ScheduleViewerContext.Provider>
}
