"use client"

import { createContext, useCallback, useLayoutEffect, useMemo, useState, type ReactNode } from "react"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { sessionKey } from "@/lib/paths"

/** `sessionStorage` key of the open window: the id of its open task, "" at the list, absent while closed. A reload restores it. */
export const OPEN_TASK_KEY = sessionKey("gigachad:scheduled-tasks")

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
  const [isOpen, setIsOpen] = useState(false)
  // eslint-disable-next-line react-hooks/set-state-in-effect -- sessionStorage is client-only, reading it in the initializer would mismatch the server render
  useLayoutEffect(() => setIsOpen(sessionStorage.getItem(OPEN_TASK_KEY) !== null), [])
  const setOpen = useCallback((next: boolean) => {
    if (next) sessionStorage.setItem(OPEN_TASK_KEY, "")
    else sessionStorage.removeItem(OPEN_TASK_KEY)
    setIsOpen(next)
  }, [])
  const value = useMemo(() => ({ isOpen, setOpen }), [isOpen, setOpen])
  return <ScheduleViewerContext.Provider value={value}>{children}</ScheduleViewerContext.Provider>
}
