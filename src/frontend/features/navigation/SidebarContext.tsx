"use client"

import { createContext, useCallback, useMemo, type ReactNode } from "react"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"

interface SidebarContextValue {
  collapsed: boolean
  toggleCollapsed: () => void
  /** Open width in px, dragged on its inner edge. */
  width: number
  setWidth: (width: number) => void
}

const SidebarContext = createContext<SidebarContextValue | null>(null)

/** Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device. */
export function SidebarProvider({ children }: { children: ReactNode }) {
  const [collapsed, setCollapsed] = useDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)
  const [width, setWidth] = useDeviceSetting(DEVICE_SETTINGS.sidebarWidth)

  const toggleCollapsed = useCallback(() => setCollapsed(!collapsed), [setCollapsed, collapsed])
  const value = useMemo(() => ({ collapsed, toggleCollapsed, width, setWidth }), [collapsed, toggleCollapsed, width, setWidth])

  return (
    <SidebarContext.Provider value={value}>
      {children}
    </SidebarContext.Provider>
  )
}

export function useSidebar() {
  return useRequiredContext(SidebarContext, "useSidebar must be inside SidebarProvider")
}
