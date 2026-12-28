// The desktop app's frame around the tab stack: sidebar, pickers, and the windows the settings menu opens over every tab.
"use client"

import { useCallback, useState, type ReactNode } from "react"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import type { WorkspaceItem } from "@/contexts/TabContext"
import type { ChatReveal, ChatRevealHit } from "@/features/chat/ChatContainer"
import { ChatPicker } from "@/features/chat/ChatPicker"
import { TabPicker } from "@/features/navigation/TabPicker"
import { PiSessionPicker } from "@/features/pi/PiSessionPicker"
import { LazyMachinesWindow, LazyPromptEditor, LazyStoreWindow } from "@/features/settings/LazySettings"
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
  const openMachines = useCallback(() => setMachinesOpen(true), [])
  return (
    // Clips the page: a surface running under the sidebar reaches left of the tab stack
    <div className="relative flex h-screen overflow-hidden">
      <ErrorBoundary resetLabel="Reload sidebar">
        <AppSidebar onOpenProject={onOpenProject} onProjectRenamed={onProjectRenamed} onNewChat={onNewChat} onOpenItem={onOpenItem} onEditPrompts={editPrompts} onOpenStore={openStore} onOpenMachines={openMachines} reveal={reveal} />
      </ErrorBoundary>
      {children}
      <ErrorBoundary resetLabel="Reload">
        <TabPicker />
        <ChatPicker onOpenChat={onOpenChat} />
        <PiSessionPicker onOpenItem={onOpenItem} />
        {promptEditorOpen && <LazyPromptEditor open onClose={() => setPromptEditorOpen(false)} />}
        {storeOpen && <LazyStoreWindow onClose={() => setStoreOpen(false)} />}
        {machinesOpen && <LazyMachinesWindow onClose={() => setMachinesOpen(false)} />}
      </ErrorBoundary>
    </div>
  )
}
