// The desktop app's frame around the tab stack: sidebar, pickers, and the windows the settings menu opens over every tab.
"use client"

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react"
import { ModeKeys } from "@/components/ui/snap-view/ModeKeys"
import { lastModeRepo } from "@/components/ui/snap-view/sidebarTools"
import { uncoverCenter } from "@/components/ui/center"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { SIDEBAR_CARD_CLASS } from "@/components/ui/SidePanel"
import { useProject } from "@/contexts/ProjectContext"
import { useHostAccess } from "@/contexts/SettingsContext"
import { shownItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import type { ChatReveal, ChatRevealHit } from "@/features/chat/ChatContainer"
import { ChatPicker } from "@/features/chat/ChatPicker"
import { TabPicker } from "@/features/navigation/TabPicker"
import { PiSessionPicker } from "@/features/pi/PiSessionPicker"
import { LazyMachinesWindow, LazyPromptEditor, LazyStoreWindow, LazyVaultAccessWindow } from "@/features/settings/LazySettings"
import { useSidebar } from "@/features/navigation/SidebarContext"
import { cn } from "@/lib/utils"
import { AppSidebar } from "./AppSidebar"

interface AppChromeProps {
  onOpenChat: (historyFile: string, qaIndex?: number, hit?: ChatRevealHit) => void
  onOpenProject: (slug: string) => void
  onProjectRenamed: (oldSlug: string, newSlug: string) => void
  onNewChat: (slug: string | null) => void
  onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void
  reveal: ChatReveal
  children: ReactNode
}

export function AppChrome({ onOpenChat, onOpenProject, onProjectRenamed, onNewChat, onOpenItem, reveal, children }: AppChromeProps) {
  const [promptEditorOpen, setPromptEditorOpen] = useState(false)
  const editPrompts = useCallback(() => setPromptEditorOpen(true), [])
  const [storeOpen, setStoreOpen] = useState(false)
  const openStore = useCallback(() => setStoreOpen(true), [])
  const [machinesOpen, setMachinesOpen] = useState(false)
  const [vaultAccessOpen, setVaultAccessOpen] = useState(false)
  const openVaultAccess = useCallback(() => setVaultAccessOpen(true), [])
  const openMachines = useCallback(() => setMachinesOpen(true), [])
  const { tab } = useTab()
  const { projects } = useProject()
  const { isCoveringCenter, isJoined } = useSidebar()
  // What the user picked shows in the center, e.g. another session
  const shown = shownItem(tab)
  const inCenter = `${shown?.path ?? ""} ${shown?.pi?.threadId ?? ""}`
  const lastTabId = useRef(tab.id)
  const lastInCenter = useRef(new Map([[tab.id, inCenter]]))
  useEffect(() => {
    const isTabSwitched = lastTabId.current !== tab.id
    const isItemChanged = lastInCenter.current.get(tab.id) !== inCenter
    // A tab come back to shows its diff as it was left
    if (isTabSwitched || isItemChanged) uncoverCenter({ isCenteredKept: !isItemChanged })
    lastTabId.current = tab.id
    lastInCenter.current.set(tab.id, inCenter)
  }, [tab.id, inCenter])
  // A session names its repository itself; a chat without a project goes on with the last one
  const repoInFront = () => tab.workspaceItem?.pi ? null : projects.find(({ slug }) => slug === tab.projectSlug)?.folder ?? lastModeRepo()
  return (
    // Clips the page: a surface running under the sidebar reaches left of the tab stack
    <div data-canvas-frame className="relative flex h-screen overflow-hidden">
      {/* The one card of sidebar and right panel where they meet */}
      {isJoined && <div aria-hidden className={cn(SIDEBAR_CARD_CLASS, "pointer-events-none absolute inset-x-5 bottom-5 top-3.5")} />}
      <ErrorBoundary resetLabel="Reload sidebar">
        <AppSidebar onOpenProject={onOpenProject} onProjectRenamed={onProjectRenamed} onNewChat={onNewChat} onOpenItem={onOpenItem} onEditPrompts={editPrompts} onOpenStore={openStore} onOpenMachines={openMachines} onOpenVaultAccess={openVaultAccess} reveal={reveal} />
      </ErrorBoundary>
      {/* Kept at full size under the sidebar, so nothing in it is laid out anew */}
      <div className={cn("contents", isCoveringCenter && "invisible")} inert={isCoveringCenter}>{children}</div>
      <ModeKeys isEnabled={useHostAccess()} repoInFront={repoInFront} />
      <ErrorBoundary resetLabel="Reload">
        <TabPicker />
        <ChatPicker onOpenChat={onOpenChat} />
        <PiSessionPicker onOpenItem={onOpenItem} />
        {promptEditorOpen && <LazyPromptEditor onClose={() => setPromptEditorOpen(false)} />}
        {storeOpen && <LazyStoreWindow onClose={() => setStoreOpen(false)} />}
        {vaultAccessOpen && <LazyVaultAccessWindow onClose={() => setVaultAccessOpen(false)} />}
        {machinesOpen && <LazyMachinesWindow onClose={() => setMachinesOpen(false)} />}
      </ErrorBoundary>
    </div>
  )
}
