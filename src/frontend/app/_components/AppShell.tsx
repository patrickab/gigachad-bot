// The app's shell: the providers around the tabs, the tab manager with its chrome, and app-wide watchers.
// - The frontmost Pi tab's thread is marked read while the page shows it; run notifications start here (`startPiNotifications`)
// - Works with TabManager, AppChrome and TabContent
"use client"

import { useCallback, useEffect, useEffectEvent, useRef, useState } from "react"
import { installClickHints } from "@gigachad/chat-ui/hints"
import "@gigachad/chat-ui/hints.css"
import type { ChatReveal, ChatRevealHit } from "@/features/chat/ChatContainer"
import { LazyProjectDashboard } from "@/features/projects/LazyProjectDashboard"
import { TabManager, type TabManagerHandle } from "@/features/navigation/TabManager"
import { nextTab, projectOfMovedFile, tabShowingItem } from "@/features/navigation/tabs"
import { BranchProvider } from "@/features/navigation/BranchContext"
import { appendComposerDraft, forgetComposerDraft, newChatDraftKey } from "@/features/conversation/composer/useComposerDraft"
import { piDraftKey } from "@/features/pi/composerInput"
import { frontTab } from "@/components/ui/snap-view/content"
import { openSnapView, snapViewKind, viewTabItem } from "@/components/ui/snap-view/defineSnapView"
import { uncoverSidebar } from "@/components/ui/SidebarTakeover"
import { closeView, closeViewsOfTab, dockView, findView, floatViewsOfTab, openViews, relocateViewProject, returnView, SIDEBAR_DOCK, watchOpenViews, type OpenView } from "@/components/ui/snap-view/openViews"
import { dockInSidebar } from "@/components/ui/snap-view/sidebarTools"
import { OpenItemProvider, SnapContentLayer } from "@/components/ui/snap-view/SnapContent"
import { SnapWindows } from "@/components/ui/snap-view/SnapWindows"
import { canvasView } from "@/features/editor/snapViews"
import "@/features/memory/snapMemoryView"
import "@/features/plugins/snapPluginView"
import { AgentWindowContext } from "@/features/factory/panel/agentWindow"
import { openAgent } from "@/features/factory/snapAgentView"
import "@/features/pi/factory/snapFactoryView"
import "@/features/pi/findings/snapFindingsView"
import "@/features/schedules/snapScheduleView"
import "@/features/workbench/snapWorkbenchView"
import "@/features/zettelkasten/snapZettelkastenView"
import { relocateComments } from "@/components/content/passages/commentStore"
import { relocatedProjectPath } from "@/lib/domain/workbench"
import { saveOpenDocument } from "@/features/editor/openDocuments"
import { storeOldScratch } from "@/features/editor/canvas/oldScratch"
import { useStore } from "@/hooks/useStore"
import { isDiskPath } from "@/lib/paths"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { ShellTerminals } from "@/features/editor/ShellTerminal"
import { useSettings } from "@/contexts/SettingsContext"
import { ProviderUsagePoll } from "@/features/navigation/ProviderUsage"
import { SidebarProvider } from "@/features/navigation/SidebarContext"
import { useEventListener } from "@/hooks/useEventListener"
import { newThreadSessionKey } from "@/features/pi/PiTab"
import { takeHostHandoff } from "@/lib/hostHandoff"
import { startPiNotifications } from "@/features/pi/notifications"
import { fileItem, newPiItem, piThreadOf, showingItem, threadItem, type Tab, type WorkspaceItem } from "@/contexts/TabContext"
import { useKernelShutdown } from "@/features/notebook/useKernelShutdown"
import { fetchPiRepositories, markThreadRead, onFileMove, watchDocumentLists } from "@/lib/client"
import type { ThreadSummary } from "@/lib/domain/threads"
import { describeError } from "@/lib/utils"
import { AmbientBackdrop } from "@/features/ambient/AmbientBackdrop"
import { loadMarkdownRenderer } from "@/components/content/markdown/loadRenderer"
import { AppChrome } from "./AppChrome"
import { TabContent, type NewChatNotice } from "./TabContent"
import { parseOpenParam, withoutOpenParam } from "./deepLink"

/** Whether `ids` already lists the ids of `tabs` in order, so a tab update that keeps them re-renders nothing. */
function hasTabIds(ids: readonly string[], tabs: readonly Tab[]): boolean {
  return ids.length === tabs.length && tabs.every((tab, index) => tab.id === ids[index])
}

/** Keep project navigation and memory shared while each tab retains its own workspace. */
export function AppShell() {
  const tabManagerRef = useRef<TabManagerHandle>(null)
  const lastProjectTabs = useRef(new Map<string, string>())
  const activeTabRef = useRef<Tab | null>(null)
  const [reveal, setReveal] = useState<ChatReveal>({ historyFile: null, qaIndex: null, seq: 0 })
  const [newChatNotice, setNewChatNotice] = useState<NewChatNotice | null>(null)
  // Project whose dashboard is showing; set from the current tab and never read back as "the" project.
  const [dashboardSlug, setDashboardSlug] = useState<string | null>(null)
  // What the shells (one per tab) need: the frontmost tab and which tabs still exist
  const [activeTabId, setActiveTabId] = useState<string | null>(null)
  const [tabIds, setTabIds] = useState<readonly string[]>([])
  const settings = useSettings()
  useKernelShutdown()

  const handleActiveTabChange = useCallback((tab: Tab) => {
    activeTabRef.current = tab
    setActiveTabId(tab.id)
    frontTab.set(tab.id)
    if (tab.projectSlug) lastProjectTabs.current.set(tab.projectSlug, tab.id)
    setDashboardSlug((current) => current === tab.projectSlug ? current : null)
    // The frontmost Pi tab's thread is read while the page shows it
    const threadId = piThreadOf(tab)
    if (threadId && document.visibilityState === "visible") markThreadRead(threadId)
  }, [])

  const openTabIds = useRef<readonly string[]>([])
  const handleTabsChange = useCallback((tabs: Tab[]) => {
    setTabIds((current) => hasTabIds(current, tabs) ? current : tabs.map((tab) => tab.id))
    // A closed tab takes the draft of its unsent new chat with it
    const open = new Set(tabs.map((tab) => tab.id))
    for (const id of openTabIds.current) {
      if (open.has(id)) continue
      forgetComposerDraft(newChatDraftKey(id))
      // A tab closed by hand took its canvas along (`onCloseTab`); one that went with its deleted file leaves it
      floatViewsOfTab(id)
    }
    openTabIds.current = [...open]
  }, [])

  const openNewTab = useCallback((patch: Partial<Tab>) => {
    tabManagerRef.current?.openTab({ ...nextTab(settings.tabDefaults), ...patch })
  }, [settings.tabDefaults])

  const openNotifiedThread = useEffectEvent((thread: ThreadSummary) => {
    const manager = tabManagerRef.current
    if (!manager) return
    const item = threadItem(thread, null)
    const isInTab = tabShowingItem(manager.getTabs(), item, activeTabRef.current?.id ?? "") !== undefined
    // `showItem` goes to the thread's tab; without one it would replace what the tab in front shows
    if (isInTab) manager.showItem(item)
    else openNewTab(showingItem(item))
  })
  useEffect(() => startPiNotifications({
    activeThread: () => activeTabRef.current && piThreadOf(activeTabRef.current),
    titleOf: (threadId) => tabManagerRef.current?.getTabs().find((tab) => piThreadOf(tab) === threadId)?.title ?? null,
    open: (thread) => openNotifiedThread(thread),
  }), [])

  const handleNewChat = useCallback((slug: string | null) => {
    openNewTab({ projectSlug: slug })
  }, [openNewTab])

  const handleOpenProject = useCallback((slug: string) => {
    const manager = tabManagerRef.current
    if (!manager) return
    const tabs = manager.getTabs()
    const remembered = tabs.find((tab) => tab.id === lastProjectTabs.current.get(slug) && tab.projectSlug === slug)
    const existing = remembered ?? tabs.findLast((tab) => tab.projectSlug === slug)
    if (existing) manager.switchToTab(existing.id)
    else handleNewChat(slug)
  }, [handleNewChat])

  const handleOpenChat = useCallback((historyFile: string, qaIndex?: number, hit?: ChatRevealHit) => {
    setReveal((current) => ({ historyFile, qaIndex: qaIndex ?? null, hit: hit ?? null, seq: current.seq + 1 }))
    tabManagerRef.current?.showChat(historyFile)
  }, [])

  // The tab that asked, not the one in front: the user may have switched tabs while the backend branched
  const handleOpenBranch = useCallback((historyFile: string, tabId: string) => {
    tabManagerRef.current?.showChat(historyFile, tabId)
  }, [])

  // Joined: a selector returns no new object
  const busyTabs = useStore(openViews, (views) => views.flatMap(({ owner }) => owner ?? []).join(" "))
  const [, setSidebarCollapsed] = useDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)
  const showInSidebar = useCallback(({ id }: Pick<OpenView, "id">) => {
    dockInSidebar(id)
    setSidebarCollapsed(false)
    uncoverSidebar()
  }, [setSidebarCollapsed])

  /** Show a stored canvas where it is open already (a tab, a side panel, the sidebar or a window), else in a new window. */
  const showCanvas = useCallback((item: WorkspaceItem) => {
    const manager = tabManagerRef.current
    if (!manager) return
    const tabs = manager.getTabs()
    if (tabShowingItem(tabs, item, activeTabRef.current?.id ?? "")) {
      manager.showItem(item)
      return
    }
    const view = findView(canvasView.kind, item)
    const dockedIn = view?.dockedIn
    if (view && dockedIn === SIDEBAR_DOCK) showInSidebar(view)
    else if (view && dockedIn && tabs.some((tab) => tab.id === dockedIn)) {
      manager.switchToTab(dockedIn)
      dockView(view.id, dockedIn)
    } else openSnapView(canvasView, { path: item.path, projectSlug: item.projectSlug })
  }, [showInSidebar])

  /** A document snapped in beside an agent's chat belongs to it from then on: that chat gets its comments and is in its history. */
  const attachToChat = useCallback(({ owner }: OpenView) => {
    if (owner) tabManagerRef.current?.attachDocument(owner)
  }, [])

  const handleOpenItem = useCallback((item: WorkspaceItem, inNewTab = false) => {
    if (inNewTab) openNewTab(showingItem(item))
    else if (item.kind === "canvas" && !isDiskPath(item.path)) showCanvas(item)
    else tabManagerRef.current?.showItem(item)
  }, [openNewTab, showCanvas])

  const openInWorkbench = useCallback((path: string) => {
    const threadId = activeTabRef.current && piThreadOf(activeTabRef.current)
    tabManagerRef.current?.showItem({ ...fileItem(path, null, true), ...(threadId && { fromThread: threadId }) })
  }, [])

  const openViewAsTab = useCallback(async (view: OpenView) => {
    if (view.owner) {
      returnView(view.id)
      tabManagerRef.current?.switchToTab(view.owner)
      return
    }
    // The tab reads the stored text
    if (!await saveOpenDocument(view.path)) return
    // Meanwhile a second click may have closed it, or it shows another path
    const current = openViews.get().find((open) => open.id === view.id)
    const kind = current && snapViewKind(current.kind)
    const item = current && kind && viewTabItem(kind, current)
    if (!item) return
    closeView(view.id)
    // An empty chat in front takes the view, so going back and forth leaves no pile of empty tabs
    const front = activeTabRef.current
    if (front && !front.workspaceItem && !front.historyFile) tabManagerRef.current?.showItem(item)
    else openNewTab({ ...showingItem(item), openedFrom: front?.id })
  }, [openNewTab])

  // A link into the app names its chat or workspace item in `?open=`, opened once at startup.
  const openFromLink = useEffectEvent(() => {
    const target = parseOpenParam(window.location.search)
    if (!target) return
    window.history.replaceState(window.history.state, "", withoutOpenParam(new URL(window.location.href)))
    if (target.kind === "chat") handleOpenChat(target.historyFile)
    else tabManagerRef.current?.showItem(target.item)
  })
  // A tick later: until then the tab manager's handle still holds the placeholder tab, not the tabs restored after a reload
  useEffect(() => {
    const timer = setTimeout(() => openFromLink())
    return () => clearTimeout(timer)
  }, [])

  // Another host's composer switched here: its draft goes on in the same project, or in a new chat where this host lacks it
  const openHandoff = useEffectEvent(async () => {
    const handoff = takeHostHandoff()
    if (!handoff) return
    const tab = nextTab(settings.tabDefaults)
    const repositories = handoff.repo ? await fetchPiRepositories().catch((reason) => {
      setNewChatNotice({ tabId: tab.id, text: `Not opened in the project ${handoff.repo}: this host's projects could not be read (${describeError(reason)})` })
      return []
    }) : []
    const repository = repositories.find(({ name }) => name === handoff.repo)
    appendComposerDraft(repository ? piDraftKey(newThreadSessionKey(repository.path)) : newChatDraftKey(tab.id), handoff.text)
    tabManagerRef.current?.openTab(repository ? { ...tab, ...showingItem(newPiItem(repository.path, null)) } : tab)
  })
  useEffect(() => void openHandoff(), [])

  const handleHistoriesMoved = useCallback((moves: ReadonlyMap<string, string>) => {
    tabManagerRef.current?.relocateHistories(moves)
  }, [])

  const handleProjectRenamed = useCallback((oldSlug: string, newSlug: string) => {
    tabManagerRef.current?.relocateProject(oldSlug, newSlug)
    relocateViewProject(oldSlug, newSlug)
    relocateComments((path) => relocatedProjectPath(path, oldSlug, newSlug))
  }, [])

  // A file moved by this device or another one moves the tabs that show it
  useEffect(() => onFileMove(({ from, to }) => tabManagerRef.current?.relocateDocument(from, to)), [])

  // Waiting comments follow their file, also one no tab shows
  useEffect(() => onFileMove(({ from, to }) => relocateComments((path) => path === from ? to : path)), [])

  useEffect(() => watchOpenViews({ projectOf: projectOfMovedFile, showsFile: (view) => snapViewKind(view.kind)?.showsFile !== false }), [])
  useEffect(() => void storeOldScratch(), [])

  // One subscription keeps the sidebar's lists current
  useEffect(() => watchDocumentLists(), [])

  // Click hints (`f`) for the whole app, the shell's clickables only
  useEffect(() => installClickHints(), [])

  // Ahead of the first conversation, which would show plain text until it is there
  useEffect(() => {
    const timer = setTimeout(loadMarkdownRenderer, 1_000)
    return () => clearTimeout(timer)
  }, [])

  useEventListener("document", "keydown", (event) => {
    if (!event.altKey || event.key !== "d") return
    event.preventDefault()
    const slug = activeTabRef.current?.projectSlug ?? null
    setDashboardSlug((current) => current ? null : slug)
  })

  const closeDashboard = useCallback(() => setDashboardSlug(null), [])

  return (
    <>
      <AmbientBackdrop />
      <BranchProvider onFileClick={handleOpenChat} onHistoriesMoved={handleHistoriesMoved}>
        <SidebarProvider>
          <TabManager
            ref={tabManagerRef}
            onTabsChange={handleTabsChange}
            onCloseTab={closeViewsOfTab}
            busyTabs={busyTabs}
            onActiveTabChange={handleActiveTabChange}
            defaultConfig={settings.tabDefaults}
            chrome={(stack) => (
              <AppChrome
                onOpenChat={handleOpenChat}
                onOpenProject={handleOpenProject}
                onProjectRenamed={handleProjectRenamed}
                onNewChat={handleNewChat}
                onOpenItem={handleOpenItem}
                reveal={reveal}
              >
                {stack}
              </AppChrome>
            )}
          >
            <OpenItemProvider value={handleOpenItem}>
              <TabContent onOpenChat={handleOpenBranch} onOpenItem={handleOpenItem} onOpenInWorkbench={openInWorkbench} reveal={reveal} newChatNotice={newChatNotice} />
            </OpenItemProvider>
          </TabManager>
          {dashboardSlug && <LazyProjectDashboard key={dashboardSlug} slug={dashboardSlug} onClose={closeDashboard} />}
          <ProviderUsagePoll />
          <AgentWindowContext.Provider value={openAgent}><SnapContentLayer onOpenItem={handleOpenItem} /></AgentWindowContext.Provider>
          <SnapWindows activeTabId={activeTabId} onOpenAsTab={(view) => void openViewAsTab(view)} onDockInSidebar={showInSidebar} onDocked={attachToChat} />
          <ShellTerminals activeTabId={activeTabId} tabIds={tabIds} />
        </SidebarProvider>
      </BranchProvider>
    </>
  )
}
