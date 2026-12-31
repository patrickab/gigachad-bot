// The app's one sidebar, for the tab in front.
// Memoized here, not on Sidebar: React 19.2 keeps stale `useEffectEvent` closures in a memo component that context re-renders.
"use client"

import { memo, useCallback, useMemo } from "react"
import { flushSync } from "react-dom"
import { snapViewKind } from "@/components/ui/snap-view/defineSnapView"
import { SidebarView, useSidebarView } from "@/components/ui/snap-view/SidebarView"
import { enterMode, isSidebarTool } from "@/components/ui/snap-view/sidebarTools"
import { sidebarTakeover, SidebarTakeoverSlot } from "@/components/ui/SidebarTakeover"
import { Sidebar } from "@/features/navigation/Sidebar"
import { useSidebar } from "@/features/navigation/SidebarContext"
import { SettingsMenu } from "@/features/settings/SettingsMenu"
import { followPickedSession } from "@/features/pi/factory/snapFactoryView"
import { SessionInbox } from "@/features/pi/SessionInbox"
import { scheduleView } from "@/features/schedules/snapScheduleView"
import type { ChatReveal } from "@/features/chat/ChatContainer"
import { useEnabledTools } from "@/features/chat/useEnabledTools"
import { WORKBENCH_KINDS } from "@/lib/domain/workbench"
import { useHostAccess, useNeovimSetting } from "@/contexts/SettingsContext"
import { useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { useStore } from "@/hooks/useStore"
import { useResource } from "@/hooks/useResource"
import { promptsResource } from "@/lib/client"

const NO_PROMPTS: Record<string, string> = {}
const openSchedules = () => enterMode(scheduleView)

interface AppSidebarProps {
  onOpenProject: (slug: string) => void
  onProjectRenamed: (oldSlug: string, newSlug: string) => void
  onNewChat: (slug: string | null) => void
  onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void
  onEditPrompts: () => void
  onOpenStore: () => void
  onOpenMachines: () => void
  onOpenVaultAccess: () => void
  reveal: ChatReveal
}

// Takes only stable callbacks and stores the chat stream never touches, so streamed tokens do not re-render navigation
export const AppSidebar = memo(function AppSidebar({ onOpenProject, onProjectRenamed, onNewChat, onOpenItem, onEditPrompts, onOpenStore, onOpenMachines, onOpenVaultAccess, reveal }: AppSidebarProps) {
  const { tab, updateConfig } = useTab()
  const { searchEnabled } = useEnabledTools()
  const neovimEnabled = useNeovimSetting().enabled
  const hostAccess = useHostAccess()
  // Both need host access for their Pi chats, LaTeX also for its build. Its source opens in Neovim, Markdown's does not
  const workbenches = useMemo(() => WORKBENCH_KINDS.filter((kind) => hostAccess && (kind === "markdown" || neovimEnabled)), [hostAccess, neovimEnabled])
  const prompts = useResource("Prompts", promptsResource) ?? NO_PROMPTS
  const renderSettings = useCallback(() => (
    <SettingsMenu prompts={prompts} config={tab.config} onConfigChange={updateConfig} onEditPrompts={onEditPrompts} onOpenSchedules={openSchedules} onOpenStore={onOpenStore} onOpenMachines={onOpenMachines} onOpenVaultAccess={onOpenVaultAccess} searchEnabled={searchEnabled} />
  ), [prompts, tab.config, updateConfig, onEditPrompts, onOpenStore, onOpenMachines, onOpenVaultAccess, searchEnabled])
  // Another chat's reveal marks no question of this one
  const activeQaIndex = reveal.historyFile === tab.historyFile ? reveal.qaIndex : null

  const view = useSidebarView()
  const takeoverHost = useStore(sidebarTakeover, (takeover) => takeover?.isCovering ? takeover.host : null)
  const { collapsed, toggleCollapsed } = useSidebar()
  const keepsInbox = view !== null && hostAccess && snapViewKind(view.kind)?.sidebarTool?.keepsInbox
  // The inbox polls while mounted
  const isInboxInSight = keepsInbox && !collapsed && !takeoverHost
  const openInFactory = (item: WorkspaceItem, isSupervisor: boolean) => {
    // The session may come to the front in another tab, which has a mode of its own
    flushSync(() => onOpenItem(item))
    followPickedSession(item.pi?.threadId ?? null, isSupervisor)
  }
  // A docked view stays mounted under the view that took the sidebar over
  const cover = (view || takeoverHost) && <>
    {view && <div className={takeoverHost ? "hidden" : "contents"}>{isInboxInSight && <SessionInbox onOpenItem={openInFactory} />}<SidebarView key={view.id} view={view} onCollapse={toggleCollapsed} /></div>}
    {takeoverHost && <SidebarTakeoverSlot host={takeoverHost} />}
  </>

  return (
    <Sidebar
      cover={cover}
      coverHasHead={Boolean(takeoverHost || view && !isSidebarTool(view))}
      onProjectSelect={onOpenProject}
      onProjectRenamed={onProjectRenamed}
      onNewChat={onNewChat}
      workbenches={workbenches}
      onItemOpen={onOpenItem}
      renderSettings={renderSettings}
      activeQaIndex={activeQaIndex}
    />
  )
})
