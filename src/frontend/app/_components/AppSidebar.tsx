// Renders the app's one Sidebar for the tab in front, apart from every chat, so streamed tokens never re-render navigation.
// Consumes the tab context (in the app's chrome: the tab in front), the shared model and prompt stores, settings and stable shell callbacks.
// Provides `AppSidebar`, memoized here rather than on Sidebar: the chrome re-renders with every tab manager change (another tab's
// title, a mode label, a peek), the sidebar only when the tab in front does. React 19.2 keeps stale `useEffectEvent` closures in a memo component that context re-renders.
// The workbench flag needs the Neovim setting (it carries the platform's `hasFeature` check) and host access.
"use client"

import { memo, useCallback } from "react"
import { SidebarView, useSidebarView } from "@/components/ui/snap-view/SidebarView"
import { sidebarTakeover, SidebarTakeoverSlot } from "@/components/ui/SidebarTakeover"
import { Sidebar } from "@/features/navigation/Sidebar"
import { useSidebar } from "@/features/navigation/SidebarContext"
import { SettingsMenu } from "@/features/settings/SettingsMenu"
import type { ChatReveal } from "@/features/chat/ChatContainer"
import { useEnabledTools } from "@/features/chat/useEnabledTools"
import { useHostAccess, useNeovimSetting } from "@/contexts/SettingsContext"
import { useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { useStore } from "@/hooks/useStore"
import { useResource } from "@/hooks/useResource"
import { modelsResource, promptsResource } from "@/lib/client"

const NO_PROMPTS: Record<string, string> = {}

interface AppSidebarProps {
  onOpenProject: (slug: string) => void
  onProjectRenamed: (oldSlug: string, newSlug: string) => void
  onNewChat: (slug: string | null) => void
  onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void
  onEditPrompts: () => void
  onOpenPackages: () => void
  onOpenMachines: () => void
  reveal: ChatReveal
}

/** The sidebar of the tab in front, fed only by stable callbacks and stores the chat stream never touches. */
export const AppSidebar = memo(function AppSidebar({ onOpenProject, onProjectRenamed, onNewChat, onOpenItem, onEditPrompts, onOpenPackages, onOpenMachines, reveal }: AppSidebarProps) {
  const { tab, updateConfig } = useTab()
  const { researchEnabled, searchEnabled } = useEnabledTools()
  // The workbench needs Neovim for the source (the setting carries the platform's check) and host access for its Pi chats and the LaTeX build;
  // the surface opens a LaTeX file in the document editor where the platform hosts no LaTeX workbench
  const neovimEnabled = useNeovimSetting().enabled
  const hostAccess = useHostAccess()
  const models = useResource("Models", modelsResource) ?? null
  const prompts = useResource("Prompts", promptsResource) ?? NO_PROMPTS
  const renderSettings = useCallback(() => (
    <SettingsMenu prompts={prompts} config={tab.config} onConfigChange={updateConfig} onEditPrompts={onEditPrompts} onOpenPackages={onOpenPackages} onOpenMachines={onOpenMachines} models={models} researchEnabled={researchEnabled} searchEnabled={searchEnabled} />
  ), [prompts, tab.config, updateConfig, onEditPrompts, onOpenPackages, onOpenMachines, models, researchEnabled, searchEnabled])
  // Another chat's reveal marks no question of this one
  const activeQaIndex = reveal.historyFile === tab.historyFile ? reveal.qaIndex : null

  const view = useSidebarView()
  const takeoverHost = useStore(sidebarTakeover, (takeover) => takeover?.isCovering ? takeover.host : null)
  const { toggleCollapsed } = useSidebar()
  // A docked view stays mounted under the view that took the sidebar over
  const cover = (view || takeoverHost) && <>
    {view && <div className={takeoverHost ? "hidden" : "contents"}><SidebarView key={view.id} view={view} onCollapse={toggleCollapsed} /></div>}
    {takeoverHost && <SidebarTakeoverSlot host={takeoverHost} />}
  </>

  return (
    <Sidebar
      cover={cover}
      onProjectSelect={onOpenProject}
      onProjectRenamed={onProjectRenamed}
      onNewChat={onNewChat}
      workbench={neovimEnabled && hostAccess}
      onItemOpen={onOpenItem}
      renderSettings={renderSettings}
      activeQaIndex={activeQaIndex}
    />
  )
})
