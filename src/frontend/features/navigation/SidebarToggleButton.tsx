// The top bar's button for the left sidebar. An open tool, e.g. memory, hides the navigation: the button then closes the tool.
"use client"

import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { sidebarTakeover } from "@/components/ui/SidebarTakeover"
import { snapViewKind } from "@/components/ui/snap-view/defineSnapView"
import { leaveMode, useShownModeKind } from "@/components/ui/snap-view/sidebarTools"
import { useStore } from "@/hooks/useStore"
import { useSidebar } from "./SidebarContext"

export function SidebarToggleButton() {
  const { collapsed, toggleCollapsed } = useSidebar()
  const isTakenOver = useStore(sidebarTakeover, (claim) => claim?.isCovering === true)
  const modeKind = useShownModeKind()
  const tool = modeKind !== null && !isTakenOver ? snapViewKind(modeKind) : undefined
  const isToolShown = tool !== undefined && !collapsed
  return <PanelToggleButton side="left" open={!collapsed} onClick={isToolShown ? leaveMode : toggleCollapsed}
    openLabel="Open sidebar" closeLabel={tool ? `Close ${tool.noun}` : "Close sidebar"} />
}
