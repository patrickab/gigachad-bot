// Whether the app's sidebar is collapsed and how wide it is, remembered on this device. Closed by default.
// - What lies over the navigation has a width of its own; once it is gone the navigation has its default width again
"use client"

import { createContext, useCallback, useEffect, useLayoutEffect, useMemo, useState, useSyncExternalStore, type ReactNode } from "react"
import { centerNeeds, isSidebarBeside, leftCover, MIN_CONTENT_PX, rightPanel, sidebarContentWidth } from "@/components/ui/center"
import { SIDE_CARD_INSET_PX } from "@/components/ui/SidePanel"
import { sidebarTakeover } from "@/components/ui/SidebarTakeover"
import { useSidebarView } from "@/components/ui/snap-view/SidebarView"
import { isSidebarTool } from "@/components/ui/snap-view/sidebarTools"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { useStore } from "@/hooks/useStore"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"

interface SidebarContextValue {
  collapsed: boolean
  toggleCollapsed: () => void
  /** Open width in px. */
  width: number
  setWidth: (width: number) => void
  /** Widest drag, undefined for the panel's own limit. */
  maxWidth?: number
  /** It lies over the center, which has no room beside it. */
  isCoveringCenter: boolean
  /** It meets the right panel, which lies over the center. */
  isJoined: boolean
}

const SidebarContext = createContext<SidebarContextValue | null>(null)

type SidebarLayer = "navigation" | "list" | "content"

function useSidebarLayer(): SidebarLayer {
  const isTakenOver = useStore(sidebarTakeover, (claim) => claim?.isCovering === true)
  const view = useSidebarView()
  if (view && isSidebarTool(view)) return "list"
  return view && !isTakenOver ? "content" : "navigation"
}

function watchWindow(onChange: () => void) {
  window.addEventListener("resize", onChange)
  return () => window.removeEventListener("resize", onChange)
}

function useLayerWidth(layer: SidebarLayer) {
  const [navigationWidth, setNavigationWidth] = useDeviceSetting(DEVICE_SETTINGS.sidebarWidth)
  const [listWidth, setListWidth] = useDeviceSetting(DEVICE_SETTINGS.sidebarListWidth)
  const [contentShare, setContentShare] = useDeviceSetting(DEVICE_SETTINGS.sidebarContentShare)
  const [isExpanded, setExpanded] = useState(false)
  const sharedWidth = useSyncExternalStore(watchWindow, () => window.innerWidth, () => 0) - SIDE_CARD_INSET_PX.side
  const isContent = layer === "content"
  const centerWidth = useStore(centerNeeds)

  const [layerBefore, setLayerBefore] = useState(layer)
  if (layer !== layerBefore) {
    setLayerBefore(layer)
    setExpanded(false)
  }
  useEffect(() => {
    if (layer === "navigation") return
    return () => setNavigationWidth(DEVICE_SETTINGS.sidebarWidth.fallback)
  }, [layer, setNavigationWidth])

  const widestContent = sharedWidth - centerWidth
  const contentWidth = sidebarContentWidth(sharedWidth, contentShare, widestContent)
  const isRoomShort = isContent && sharedWidth > 0 && widestContent < MIN_CONTENT_PX
  const isFull = isContent && (isExpanded || isRoomShort)
  const setContentWidth = useCallback((width: number) => {
    const isRoomLeft = width <= widestContent
    setExpanded(!isRoomLeft)
    if (isRoomLeft) setContentShare(width / sharedWidth)
  }, [sharedWidth, widestContent, setContentShare])

  if (layer === "navigation") return { isFull, isRoomShort, setExpanded, width: navigationWidth, setWidth: setNavigationWidth }
  if (layer === "list") return { isFull, isRoomShort, setExpanded, width: listWidth, setWidth: setListWidth }
  return {
    isFull, isRoomShort, setExpanded,
    width: isFull ? sharedWidth - SIDE_CARD_INSET_PX.side : contentWidth,
    setWidth: setContentWidth,
    maxWidth: widestContent,
  }
}

/** While a view has taken the sidebar over, collapsing concerns that view and is not remembered. */
export function SidebarProvider({ children }: { children: ReactNode }) {
  const [ownCollapsed, setOwnCollapsed] = useDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)
  const layer = useSidebarLayer()
  const { width, setWidth, maxWidth, isFull, isRoomShort, setExpanded } = useLayerWidth(layer)

  const takenOpen = useStore(sidebarTakeover, (takeover) => takeover?.isOpen)
  const collapsed = takenOpen === undefined ? ownCollapsed : !takenOpen
  const setCollapsed = useCallback((isCollapsed: boolean) => {
    const takeover = sidebarTakeover.get()
    if (isCollapsed) setExpanded(false)
    if (takeover) takeover.show({ isOpen: !isCollapsed })
    else setOwnCollapsed(isCollapsed)
  }, [setOwnCollapsed, setExpanded])
  const toggleCollapsed = useCallback(() => setCollapsed(!collapsed), [setCollapsed, collapsed])
  const isCoveringCenter = isFull && !collapsed
  const isBeside = !collapsed && !isCoveringCenter
  const isJoined = useStore(rightPanel, (panel) => panel?.isCovering === true && !panel.isCentered) && isBeside
  // Without room for both, content pulled off the center closes, and the width of that pull is none to keep
  const dragTo = useCallback((next: number) => {
    const isPulledOff = isRoomShort && maxWidth !== undefined && next <= maxWidth
    if (isPulledOff) setCollapsed(true)
    else setWidth(next)
  }, [isRoomShort, maxWidth, setCollapsed, setWidth])

  useLayoutEffect(() => {
    if (layer !== "content") return
    leftCover.set({
      isCovering: isCoveringCenter,
      setCovering: (isCovering) => {
        setExpanded(isCovering)
        if (isCovering || isRoomShort) setCollapsed(!isCovering)
      },
    })
    return () => leftCover.set(null)
  }, [layer, isCoveringCenter, isRoomShort, setExpanded, setCollapsed])

  useLayoutEffect(() => {
    isSidebarBeside.set(isBeside)
    return () => isSidebarBeside.set(false)
  }, [isBeside])

  const value = useMemo(() => ({ collapsed, toggleCollapsed, width, setWidth: dragTo, maxWidth, isCoveringCenter, isJoined }), [collapsed, toggleCollapsed, width, dragTo, maxWidth, isCoveringCenter, isJoined])

  return (
    <SidebarContext.Provider value={value}>
      {children}
    </SidebarContext.Provider>
  )
}

export function useSidebar() {
  return useRequiredContext(SidebarContext, "useSidebar must be inside SidebarProvider")
}
