// The desktop app's frame around the tab stack: sidebar, pickers, and the windows the settings menu opens over every tab.
"use client"

import { useEffect, useRef, useState, type ReactNode } from "react"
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
import type { SettingsWindow } from "@/features/settings/LazySettings"
import { useSidebar } from "@/features/navigation/SidebarContext"
import { cn } from "@/lib/utils"
import { AppSidebar } from "./AppSidebar"

interface AppChromeProps {
  onOpenChat: (historyFile: string, qaIndex?: number, hit?: ChatRevealHit) => void
  onOpenProject: (slug: string) => void
  saveProjectDocuments: (slug: string) => Promise<boolean> | null
  onProjectRenamed: (oldSlug: string, newSlug: string) => void
  onNewChat: (slug: string | null) => void
  onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void
  reveal: ChatReveal
  children: ReactNode
}

export function AppChrome({ onOpenChat, onOpenProject, saveProjectDocuments, onProjectRenamed, onNewChat, onOpenItem, reveal, children }: AppChromeProps) {
  // Held here, as the settings menu that opens it unmounts when it closes
  const [settingsWindow, setSettingsWindow] = useState<SettingsWindow | null>(null)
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
    <div className="relative flex h-screen overflow-hidden">
      {/* The one card of sidebar and right panel where they meet */}
      {isJoined && <div aria-hidden className={cn(SIDEBAR_CARD_CLASS, "pointer-events-none absolute inset-x-5 bottom-5 top-3.5")} />}
      <ErrorBoundary resetLabel="Reload sidebar">
        <AppSidebar onOpenProject={onOpenProject} saveProjectDocuments={saveProjectDocuments} onProjectRenamed={onProjectRenamed} onNewChat={onNewChat} onOpenItem={onOpenItem} onOpenSettingsWindow={setSettingsWindow} reveal={reveal} />
      </ErrorBoundary>
      {/* Kept at full size under the sidebar, so nothing in it is laid out anew */}
      <div className={cn("contents", isCoveringCenter && "invisible")} inert={isCoveringCenter}>{children}</div>
      <ModeKeys isEnabled={useHostAccess()} repoInFront={repoInFront} />
      <ErrorBoundary resetLabel="Reload">
        <TabPicker />
        <ChatPicker onOpenChat={onOpenChat} />
        <PiSessionPicker onOpenItem={onOpenItem} />
        {settingsWindow && <settingsWindow.Window onClose={() => setSettingsWindow(null)} />}
      </ErrorBoundary>
    </div>
  )
}
