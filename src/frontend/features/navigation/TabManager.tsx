// The tab manager: open tabs (restored from sessionStorage), the active tab and the tab switcher's previews.
// - A tab's content mounts once the tab is first in front or previewed and stays mounted until the tab closes. Until then a
//   restored tab is only its `Tab` record, so whatever must hold for every tab works on `tabs`, never inside the content
// - Every way the user opens or switches to something passes `recordOpening`, which starts its performance record: the tab
//   manager ends `switch_tab`, the views end the rest. What the app changes itself (restored, deleted, moved) starts nothing
// - Works with tabs.ts (the pure tab logic), useWorkspaceSwitch, and AppShell, which hands in chrome and content
"use client"

import { useCallback, useEffect, useEffectEvent, useImperativeHandle, useLayoutEffect, useMemo, useReducer, useRef, useState } from "react"
import { isEditableTarget } from "@/lib/utils"
import { PICKER_PANEL_RADIUS_PX } from "@/components/ui/CommandPicker"
import { returnClosedView } from "@/components/ui/snap-view/openViews"
import { DEFAULT_TAB_CONFIG, type TabConfig } from "@/contexts/SettingsContext"
import { piThreadOf, ChromeTabContext, ShowTabContext, TabActivityContext, TabContext, TabPeekContext, chatProjectOf, showingItem, shownItem, type Tab, type TabActions, type TabContextValue, type WorkspaceItem } from "@/contexts/TabContext"
import { useDisplayName } from "@/contexts/ProjectContext"
import { parseHistoryFile } from "@/lib/domain/historyFile"
import { useEventListener } from "@/hooks/useEventListener"
import { announceFileClosed, liveThread, onFileRemoval } from "@/lib/client"
import { sessionKey } from "@/lib/paths"
import { parseFactoryPath } from "@/features/factory/items"
import { MAIN_OPENED_EVENT } from "@/lib/findInPage"
import { cancelInteraction, interactionPainted, startInteraction, type InteractionName } from "@/lib/perf"
import { ITEM_KINDS } from "./itemKinds"
import { TabStripContext, filesOfTabs, nextTab, opensBesideWorkbench, parseSavedTabs, relocatedTab, renamedTab, tabAfterClosing, tabLabel, tabShowingItem, tabsAfterRemoval, texBufferShown, texProjectTab, type TabPeek, type TabStripValue } from "./tabs"
import { WORKSPACE_SWITCH_MS, useWorkspaceSwitch } from "./useWorkspaceSwitch"

interface TabManagerProps {
  /** Rendered once per tab inside that tab's `TabContext`, from the first time the tab is shown. */
  children: React.ReactNode
  /** The app's chrome, rendered once inside the `TabContext` of the tab in front. Gets the tab stack to place. */
  chrome?: (stack: React.ReactNode) => React.ReactNode
  onTabsChange?: (tabs: Tab[]) => void
  /** The user closes tab `id`, before it goes; a tab whose file is deleted goes without. */
  onCloseTab?: (id: string) => void
  /** Ids of the tabs whose content also shows outside them, joined by spaces: they are mounted and nothing opened replaces what they show. */
  busyTabs?: string
  onActiveTabChange?: (tab: Tab) => void
  /** Called once at startup, when `ref` holds the tabs of the last page load, also when none were stored. */
  onTabsRestored?: () => void
  defaultConfig?: TabConfig
  ref?: React.Ref<TabManagerHandle>
}

export interface TabManagerHandle {
  switchToTab: (tabId: string) => void
  getTabs: () => Tab[]
  openTab: (tab: Tab) => void
  /** Show the chat in the tab `tabId`, by default the one in front. */
  showChat: (historyFile: string, tabId?: string) => void
  showItem: (item: WorkspaceItem) => void
  /** Make the agent thread in front the chat of the workbench document tab `tabId` holds. Nothing changes when that tab itself or no agent thread is in front. */
  attachDocument: (tabId: string) => void
  relocateHistories: (moves: ReadonlyMap<string, string>) => void
  /** Point every tab of project `oldSlug` at `newSlug`: files reload from the moved keys, a chat keeps its messages. */
  relocateProject: (oldSlug: string, newSlug: string) => void
  /** Point every tab holding the file `oldPath` at `newPath` and its project, a workbench file keeps its editor session. */
  relocateDocument: (oldPath: string, newPath: string) => void
}

/** A tab's latest activity description, and whether the switcher shows a spinner for it. */
interface TabMode {
  label: string
  loading: boolean
}

const INITIAL_TAB: Tab = nextTab()

/** sessionStorage key of the open tabs: a reload of the browser tab (or a dev full refresh) restores them. */
const SAVED_TABS_KEY = sessionKey("gigachad:tabs")

/** Corner radius inside the preview window's 1px border, the peeked tab is clipped to it. */
const PEEK_RADIUS_PX = PICKER_PANEL_RADIUS_PX - 1

/**
 * Lay the peeked tab container inside `root` over `slot`, scaled from its full size, every animation frame until the peek ends.
 *
 * - The tab keeps its layout size, so it renders exactly as it would frontmost, only smaller
 * - Follows the slot as the preview card moves to the highlighted row
 */
function usePeekOverSlot(root: React.RefObject<HTMLDivElement | null>, peekedTabId: string | null, slot: HTMLElement | null) {
  useLayoutEffect(() => {
    const container = root.current?.querySelector<HTMLElement>(":scope > [data-phase='peek']")
    if (!peekedTabId || !slot || !container || !root.current) return
    const host = root.current
    let request = 0
    const follow = () => {
      const box = slot.getBoundingClientRect()
      const origin = host.getBoundingClientRect()
      const scale = host.offsetWidth > 0 ? box.width / host.offsetWidth : 1
      container.style.transform = `translate(${box.left - origin.left}px, ${box.top - origin.top}px) scale(${scale})`
      container.style.borderRadius = `${PEEK_RADIUS_PX / scale}px`
      request = requestAnimationFrame(follow)
    }
    follow()
    return () => {
      cancelAnimationFrame(request)
      container.style.transform = ""
      container.style.borderRadius = ""
    }
  }, [root, peekedTabId, slot])
}

/** The tabs shown so far, `activeId` and `peekedId` included: the ones whose content is mounted. */
function useOpenedTabs(activeId: string, peekedId: string | null): ReadonlySet<string> {
  const [opened, setOpened] = useState<ReadonlySet<string>>(() => new Set([activeId]))
  const isPeekNew = peekedId !== null && !opened.has(peekedId)
  if (opened.has(activeId) && !isPeekNew) return opened
  const withShown = new Set(opened).add(activeId)
  if (peekedId !== null) withShown.add(peekedId)
  // Set while rendering, so the content is there in the commit that shows the tab and dissolves in with it
  setOpened(withShown)
  return withShown
}

/** What opening something in a tab waits for: only the latest runs, the user left what an earlier one opened. */
const CONTENT_INTERACTIONS: readonly InteractionName[] = ["open_session", "return_session", "open_chat", "open_file", "open_diff", "open_board"]

/** Names what `tab` shows; a workbench keeps its name through a rename and another buffer of its LaTeX project. */
function contentKey(tab: Tab): string {
  const item = shownItem(tab)
  if (!item) return `chat:${tab.historyFile ?? ""}`
  return [item.kind, item.sessionKey ?? item.path, item.pi?.threadId ?? item.pi?.sessionId ?? ""].join(":")
}

function startSessionInteraction(threadId: string) {
  const isLoaded = liveThread(threadId).store.get().isLoaded
  startInteraction(isLoaded ? "return_session" : "open_session", { key: threadId })
}

/** Start the interaction of the chat, file, diff or board `tab` shows; other items have no view that would end one. */
function startContentInteraction(tab: Tab) {
  const item = shownItem(tab)
  if (!item) {
    if (tab.historyFile) startInteraction("open_chat", { key: tab.historyFile })
    return
  }
  const isBoard = item.kind === "factory" && parseFactoryPath(item.path).taskId === null
  if (ITEM_KINDS[item.kind].holdsFile) startInteraction("open_file", { key: item.path })
  else if (item.kind === "diff") startInteraction("open_diff")
  else if (isBoard) startInteraction("open_board")
}

/** Start recording what the user waits for when `next` comes to the front; `open` are the tabs until now, `activeId` the one in front. */
function startOpening(next: Tab, open: readonly Tab[], activeId: string) {
  const previous = open.find((tab) => tab.id === next.id)
  const isSwitch = previous !== undefined && next.id !== activeId
  const isNewContent = previous === undefined || contentKey(previous) !== contentKey(next)
  if (!isSwitch && !isNewContent) return
  CONTENT_INTERACTIONS.forEach(cancelInteraction)
  if (isSwitch) startInteraction("switch_tab", { key: next.id })
  const threadId = piThreadOf(next)
  if (threadId) startSessionInteraction(threadId)
  else if (isNewContent) startContentInteraction(next)
}

type UpdateTab = (id: string, patch: (tab: Tab) => Partial<Tab>) => void
type ReplaceItem = (id: string, item: WorkspaceItem) => void
type SetMode = (id: string, label: string, loading?: boolean) => void

/** The actions bound to tab `id`. */
function tabActions(id: string, updateTab: UpdateTab, replaceItem: ReplaceItem, setMode: SetMode): TabActions {
  return {
    setModeLabel: (label, loading) => setMode(id, label, loading),
    updateConfig: (config) => updateTab(id, (t) => ({ config: { ...t.config, ...config } })),
    setWorkspaceItem: (workspaceItem) => replaceItem(id, workspaceItem),
    // From here on the tab is a chat of its own, no longer one laid over another tab
    hideItem: () => updateTab(id, (t) => ({ itemHidden: true, openedFrom: undefined, projectSlug: chatProjectOf(t) })),
    dropItem: () => updateTab(id, (t) => ({ workspaceItem: null, itemHidden: false, openedFrom: undefined, projectSlug: chatProjectOf(t) })),
    setHistoryFile: (historyFile) => updateTab(id, () => ({ historyFile })),
    setTitle: (title) => updateTab(id, () => ({ title })),
  }
}

/** Provides one tab's state and actions; memoized so the context only changes with the tab or its active flag. */
function TabScope({ tab, isActive, updateTab, replaceItem, setMode, children }: {
  tab: Tab
  isActive: boolean
  updateTab: UpdateTab
  replaceItem: ReplaceItem
  setMode: SetMode
  children: React.ReactNode
}) {
  // One stable action set per tab. Consumers list these as effect dependencies, so a
  // fresh closure per render re-fires them all, and two mode-label producers in one
  // tab (the chat label plus an open document's filename) then overwrite each other forever.
  // TabScope is keyed by tab id, so the actions are built once for the tab's lifetime.
  const [actions] = useState(() => tabActions(tab.id, updateTab, replaceItem, setMode))
  const value = useMemo<TabContextValue>(() => ({ tab, isActive, ...actions }), [tab, isActive, actions])
  return <TabContext.Provider value={value}>{children}</TabContext.Provider>
}

/** The tab in front as the app's chrome sees it: its actions change with the tab in front, they survive its chat changing. */
function ActiveTabScope({ tab, updateTab, replaceItem, setMode, children }: {
  tab: Tab
  updateTab: UpdateTab
  replaceItem: ReplaceItem
  setMode: SetMode
  children: React.ReactNode
}) {
  const actions = useMemo(() => tabActions(tab.id, updateTab, replaceItem, setMode), [tab.id, updateTab, replaceItem, setMode])
  const value = useMemo<TabContextValue>(() => ({ tab, isActive: true, ...actions }), [tab, actions])
  return <ChromeTabContext.Provider value={value}>{children}</ChromeTabContext.Provider>
}

export function TabManager({ children, chrome, busyTabs = "", onTabsChange, onCloseTab, onActiveTabChange, onTabsRestored, defaultConfig = DEFAULT_TAB_CONFIG, ref }: TabManagerProps) {
  const [tabs, setTabs] = useState<Tab[]>([INITIAL_TAB])
  const { activeTab, setActiveTab, phaseOf, isShown, onAnimationEnd } = useWorkspaceSwitch(INITIAL_TAB.id)
  const [modes, setModes] = useState<Record<string, TabMode>>({})
  const [peek, setPeek] = useState<TabPeek | null>(null)
  const rootRef = useRef<HTMLDivElement>(null)
  const onTabsChangeRef = useRef(onTabsChange)
  useEffect(() => { onTabsChangeRef.current = onTabsChange }, [onTabsChange])
  // What the state holds, kept ahead of it by removals so several in one tick each see the previous one's result.
  const shown = useRef({ tabs, activeTab })
  useEffect(() => { shown.current = { tabs, activeTab } }, [tabs, activeTab])
  // Restored after hydration, the server renders the initial tab. The ref survives Strict Mode's effect replay, which would restore the initial tab saved meanwhile.
  const restored = useRef(false)
  const [areTabsRestored, setAreTabsRestored] = useState(false)
  useLayoutEffect(() => {
    if (restored.current) return
    restored.current = true
    setAreTabsRestored(true)
    const saved = parseSavedTabs(window.sessionStorage.getItem(SAVED_TABS_KEY))
    if (!saved) return
    shown.current = { tabs: saved.tabs, activeTab: saved.activeId }
    // eslint-disable-next-line react-hooks/set-state-in-effect -- sessionStorage is client-only, restoring it in the initializer would mismatch the server render
    setTabs(saved.tabs)
    setActiveTab(saved.activeId)
  }, [setActiveTab])
  useEffect(() => {
    if (restored.current) window.sessionStorage.setItem(SAVED_TABS_KEY, JSON.stringify({ tabs, activeId: activeTab }))
  }, [tabs, activeTab])

  // Counts what the user opened, also what is in front already. Announced once it is on the page
  const [openings, countOpening] = useReducer((count: number) => count + 1, 0)
  useEffect(() => { if (openings > 0) window.dispatchEvent(new Event(MAIN_OPENED_EVENT)) }, [openings])
  const recordOpening = useCallback((next: Tab) => {
    startOpening(next, shown.current.tabs, shown.current.activeTab)
    countOpening()
  }, [])
  useEffect(() => interactionPainted("switch_tab", "shown", { key: activeTab }), [activeTab])

  const switchToTab = useCallback((id: string) => {
    const next = shown.current.tabs.find((tab) => tab.id === id)
    if (next) recordOpening(next)
    setActiveTab(id)
  }, [recordOpening, setActiveTab])

  const openInNewTab = (patch: Partial<Tab>) => {
    const opened = { ...nextTab(defaultConfig), ...patch }
    recordOpening(opened)
    setTabs((prev) => [...prev, opened])
    setActiveTab(opened.id)
  }

  const updateTab = useCallback((id: string, patch: (tab: Tab) => Partial<Tab>) => {
    setTabs((prev) => prev.map((t) => (t.id === id ? { ...t, ...patch(t) } : t)))
  }, [])

  const replaceItem = useCallback((id: string, item: WorkspaceItem) => {
    const front = shown.current.tabs.find((tab) => tab.id === shown.current.activeTab)
    if (front?.id === id) {
      const next = { ...front, ...showingItem(item) }
      const former = shownItem(front)
      // The same item with another chat session, or a new thread's first message, opens nothing
      if (former?.kind === item.kind && former.path === item.path) startOpening(next, shown.current.tabs, shown.current.activeTab)
      else recordOpening(next)
    }
    updateTab(id, () => showingItem(item))
  }, [recordOpening, updateTab])

  useImperativeHandle(ref, () => ({
    switchToTab,
    getTabs: () => tabs,
    openTab: (tab: Tab) => {
      recordOpening(tab)
      // A tab opened here brings a new chat, in the tab's project
      setTabs((prev) => [...prev, { ...tab, chatProjectSlug: tab.projectSlug }])
      setActiveTab(tab.id)
    },
    showChat: (historyFile, tabId = activeTab) => {
      if (busyTabs.split(" ").includes(tabId)) {
        openInNewTab({ historyFile, projectSlug: parseHistoryFile(historyFile).slug })
        return
      }
      const front = tabs.find((tab) => tab.id === activeTab)
      if (front?.id === tabId) recordOpening({ ...front, historyFile, itemHidden: true })
      updateTab(tabId, (tab) => ({
        projectSlug: parseHistoryFile(historyFile).slug,
        openedFrom: undefined,
        ...(tab.historyFile !== historyFile ? {
          historyFile, chatId: crypto.randomUUID(), title: null, workspaceItem: null, itemHidden: false,
          config: { ...tab.config, tools: null },
        } : { itemHidden: true }),
      }))
    },
    showItem: (item) => {
      // A file open in another tab switches there instead of showing twice.
      const open = tabShowingItem(tabs, item, activeTab)
      if (open) {
        // The tab may hold the item hidden behind its chat ("Close file"): show it again, with the tab's own item (its chat session, editor session key)
        const held = open.workspaceItem
        recordOpening({ ...open, itemHidden: false })
        if (held && open.itemHidden) updateTab(open.id, () => ({ itemHidden: false, projectSlug: held.projectSlug }))
        returnClosedView(open.id)
        setActiveTab(open.id)
        return
      }
      // An image never replaces a LaTeX workbench: it opens in a new tab, so the editor session survives.
      if (opensBesideWorkbench(tabs.find((tab) => tab.id === activeTab), item)) {
        openInNewTab({ ...showingItem(item), chatProjectSlug: item.projectSlug })
        return
      }
      // Another file of an open LaTeX project switches that tab's buffer instead of taking the current tab.
      const project = texProjectTab(tabs, item, activeTab)
      if (project) {
        recordOpening(texBufferShown(project, item.path))
        updateTab(project.id, (tab) => texBufferShown(tab, item.path))
        returnClosedView(project.id)
        setActiveTab(project.id)
        return
      }
      if (busyTabs.split(" ").includes(activeTab)) {
        openInNewTab({ ...showingItem(item), chatProjectSlug: item.projectSlug })
        return
      }
      // A document never replaces an agent's chat: it opens in a tab of its own, tied to that chat only when the item says so (`fromThread`)
      const front = tabs.find((tab) => tab.id === activeTab)
      if (front && item.kind === "workbench" && piThreadOf(front)) {
        openInNewTab({ ...showingItem(item), chatProjectSlug: item.projectSlug, openedFrom: activeTab })
        return
      }
      if (front) recordOpening({ ...front, ...showingItem(item) })
      updateTab(activeTab, (tab) => ({
        ...showingItem(item),
        // Reopening the same project's architecture keeps the system it shows.
        workspaceItem: item.kind === "architecture" && tab.workspaceItem?.kind === "architecture"
          && tab.workspaceItem.projectSlug === item.projectSlug ? tab.workspaceItem : item,
      }))
    },
    attachDocument: (tabId) => {
      const front = tabs.find((tab) => tab.id === activeTab)
      const threadId = front && piThreadOf(front)
      if (!threadId || front.id === tabId) return
      updateTab(tabId, ({ workspaceItem }) => (
        workspaceItem?.kind === "workbench" ? { workspaceItem: { ...workspaceItem, chat: { sessionId: threadId } } } : {}
      ))
    },
    relocateHistories: (moves) => {
      setTabs((current) => current.map((tab) => {
        const historyFile = tab.historyFile ? moves.get(tab.historyFile) : undefined
        return historyFile ? {
          ...tab, historyFile,
          projectSlug: shownItem(tab) === null ? parseHistoryFile(historyFile).slug : tab.projectSlug,
        } : tab
      }))
    },
    relocateProject: (oldSlug, newSlug) => {
      setTabs((current) => current.map((tab) => relocatedTab(tab, oldSlug, newSlug)))
    },
    relocateDocument: (oldPath, newPath) => {
      setTabs((current) => current.map((tab) => renamedTab(tab, oldPath, newPath)))
    },
  }), [tabs, activeTab, updateTab, setActiveTab, switchToTab, recordOpening, defaultConfig, busyTabs])

  useEffect(() => {
    onTabsChangeRef.current?.(tabs)
  }, [tabs])

  // A file or folder deleted by this device or another one closes the tabs showing it, the last tab becomes a fresh chat.
  const closeRemoved = useEffectEvent((path: string) => {
    const next = tabsAfterRemoval(shown.current.tabs, path, shown.current.activeTab, () => nextTab(defaultConfig))
    if (next.tabs === shown.current.tabs) return
    shown.current = { tabs: next.tabs, activeTab: next.activeId }
    setTabs(next.tabs)
    setActiveTab(next.activeId)
  })
  useEffect(() => onFileRemoval((path) => closeRemoved(path)), [])

  // Editors keep state outside the tab that their unmount does not end (a notebook's kernel), so a file the last tab holding it let go of is announced.
  const heldFiles = useRef<Set<string> | null>(null)
  useEffect(() => {
    const held = filesOfTabs(tabs)
    for (const path of heldFiles.current ?? held) if (!held.has(path)) announceFileClosed(path)
    heldFiles.current = held
  }, [tabs])

  // Every change of the tabs or the tab in front sets both in one batch: a missing front tab is a bug, never a fallback
  const front = tabs.find((tab) => tab.id === activeTab)
  if (!front) throw new Error(`The tab in front, ${activeTab}, is not open`)
  useEffect(() => { onActiveTabChange?.(front) }, [front, onActiveTabChange])

  // After the effects above, so the listener finds the restored tabs and the one in front already reported
  const announceRestoredTabs = useEffectEvent(() => onTabsRestored?.())
  useEffect(() => { if (areTabsRestored) announceRestoredTabs() }, [areTabsRestored])

  const addTab = useCallback(({ activate = true }: { activate?: boolean } = {}) => {
    const tab = nextTab(defaultConfig)
    tab.projectSlug = tabs.find((current) => current.id === activeTab)?.projectSlug ?? null
    tab.chatProjectSlug = tab.projectSlug
    setTabs((prev) => [...prev, tab])
    if (activate) {
      recordOpening(tab)
      setActiveTab(tab.id)
    }
    return tab.id
  }, [defaultConfig, tabs, activeTab, recordOpening, setActiveTab])

  // Closing the last tab leaves a fresh chat, the start page
  const closeTab = useCallback((id: string) => {
    onCloseTab?.(id)
    if (tabs.length <= 1) {
      const fresh = nextTab(defaultConfig)
      recordOpening(fresh)
      setTabs([fresh])
      setActiveTab(fresh.id)
      return
    }
    setTabs((prev) => prev.filter((t) => t.id !== id))
    if (id === activeTab) switchToTab(tabAfterClosing(tabs, id))
  }, [tabs, activeTab, setActiveTab, switchToTab, recordOpening, defaultConfig, onCloseTab])

  const cycleTab = useCallback((delta: 1 | -1) => {
    const idx = tabs.findIndex((t) => t.id === activeTab)
    switchToTab(tabs[(idx + delta + tabs.length) % tabs.length].id)
  }, [tabs, activeTab, switchToTab])

  useEventListener("document", "keydown", (e) => {
    if (e.altKey && e.key === "t") {
      e.preventDefault()
      addTab()
    }
    if (e.altKey && e.key === "w") {
      e.preventDefault()
      closeTab(activeTab)
    }
    if (e.key === "Tab" && !e.altKey && !e.ctrlKey && !e.metaKey) {
      const target = e.target as HTMLElement
      if (!isEditableTarget(target) && !target.closest("[data-file-tree]")) {
        e.preventDefault()
        cycleTab(e.shiftKey ? -1 : 1)
      }
    }
  })

  const shownName = useDisplayName()
  // The frontmost tab shows itself, a closed one nothing
  const peekedTabId = peek && peek.id !== activeTab && tabs.some((tab) => tab.id === peek.id) ? peek.id : null
  usePeekOverSlot(rootRef, peekedTabId, peek?.slot ?? null)
  const openedTabs = useOpenedTabs(activeTab, peekedTabId)
  const setMode = useCallback((id: string, label: string, loading = false) => {
    setModes((prev) => (prev[id]?.label === label && prev[id].loading === loading ? prev : { ...prev, [id]: { label, loading } }))
  }, [])

  // When the user last worked in each tab (`useMarkTabActivity`), the picker lists the most recent first
  const activityAt = useRef(new Map<string, number>())
  const markActivity = useCallback((id: string) => { activityAt.current.set(id, Date.now()) }, [])

  const strip = useMemo<TabStripValue>(() => ({
    tabs,
    activityAt: (id) => activityAt.current.get(id) ?? 0,
    activeTabId: activeTab,
    labelOf: (tab) => tabLabel(tab, modes[tab.id]?.label, shownName),
    isLoading: (tab) => modes[tab.id]?.loading ?? false,
    select: switchToTab,
    close: closeTab,
    add: addTab,
    peek: setPeek,
    stackAspect: () => {
      const box = rootRef.current
      return box && box.offsetHeight > 0 ? box.offsetWidth / box.offsetHeight : undefined
    },
  }), [tabs, activeTab, modes, shownName, closeTab, addTab, switchToTab])

  const stack = (
    <div ref={rootRef} data-tab-stack className="relative h-full min-w-0 flex-1" style={{ "--workspace-switch-duration": `${WORKSPACE_SWITCH_MS}ms` } as React.CSSProperties}>
      {tabs.map((tab) => (
        <div
          key={tab.id}
          className="workspace-tab absolute inset-0 h-full"
          data-phase={tab.id === peekedTabId ? "peek" : phaseOf(tab.id)}
          aria-hidden={tab.id !== activeTab}
          inert={tab.id !== activeTab}
          onAnimationEnd={(event) => onAnimationEnd(tab.id, event.animationName)}
          style={{ display: isShown(tab.id) || tab.id === peekedTabId ? undefined : "none" }}
        >
          {(openedTabs.has(tab.id) || busyTabs.split(" ").includes(tab.id)) && (
            <TabScope key={tab.chatId} tab={tab} isActive={tab.id === activeTab} updateTab={updateTab} replaceItem={replaceItem} setMode={setMode}>
              {children}
            </TabScope>
          )}
        </div>
      ))}
    </div>
  )

  return (
    <TabStripContext.Provider value={strip}>
      <ShowTabContext.Provider value={switchToTab}><TabActivityContext.Provider value={markActivity}>
        <TabPeekContext.Provider value={peekedTabId}>
          {chrome ? <ActiveTabScope tab={front} updateTab={updateTab} replaceItem={replaceItem} setMode={setMode}>{chrome(stack)}</ActiveTabScope> : stack}
        </TabPeekContext.Provider>
      </TabActivityContext.Provider></ShowTabContext.Provider>
    </TabStripContext.Provider>
  )
}
