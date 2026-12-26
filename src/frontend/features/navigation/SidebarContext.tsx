"use client"

import { createContext, useCallback, useMemo, type ReactNode } from "react"
import { sidebarTakeover } from "@/components/ui/SidebarTakeover"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { useStore } from "@/hooks/useStore"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"

interface SidebarContextValue {
  collapsed: boolean
  toggleCollapsed: () => void
  /** Open width in px, dragged on its inner edge. */
  width: number
  setWidth: (width: number) => void
}

const SidebarContext = createContext<SidebarContextValue | null>(null)

/**
 * Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device.
 * While a view has taken the sidebar over, open or shut is that view's and nothing of it is remembered.
 */
export function SidebarProvider({ children }: { children: ReactNode }) {
  const [ownCollapsed, setOwnCollapsed] = useDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)
  const [width, setWidth] = useDeviceSetting(DEVICE_SETTINGS.sidebarWidth)

  const takenOpen = useStore(sidebarTakeover, (takeover) => takeover?.isOpen)
  const collapsed = takenOpen === undefined ? ownCollapsed : !takenOpen
  const toggleCollapsed = useCallback(() => {
    const takeover = sidebarTakeover.get()
    if (takeover) takeover.show({ isOpen: !takeover.isOpen })
    else setOwnCollapsed(!ownCollapsed)
  }, [setOwnCollapsed, ownCollapsed])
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
