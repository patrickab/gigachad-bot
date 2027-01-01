// Holds the desktop app's open tabs, across a reload too, and shows the one in front.
// A tab's content mounts once the tab is first in front or previewed and stays mounted until the tab closes.
"use client"

import { useCallback, useEffect, useEffectEvent, useImperativeHandle, useLayoutEffect, useMemo, useReducer, useRef, useState } from "react"
import { createStore } from "@/lib/store"
import { isEditableTarget } from "@/lib/utils"
import { PICKER_PANEL_RADIUS_PX } from "@/components/ui/CommandPicker"
import { returnClosedView } from "@/components/ui/snap-view/openViews"
import { DEFAULT_TAB_CONFIG, type TabConfig } from "@/contexts/SettingsContext"
import { piThreadOf, ChromeTabContext, CloseTabContext, ShowTabContext, TabActivityContext, TabPeekContext, TabProvider, chatProjectOf, showingItem, shownItem, type Tab, type TabActions, type TabContextValue, type WorkspaceItem } from "@/contexts/TabContext"
import { parseHistoryFile } from "@/lib/domain/historyFile"
import { useEventListener } from "@/hooks/useEventListener"
import { useStore } from "@/hooks/useStore"
import { announceFileClosed, liveThread, onFileRemoval } from "@/lib/client"
import { workbenchKindOf } from "@/lib/domain/workbench"
import { sessionKey } from "@/lib/paths"
import { parseFactoryPath } from "@/features/factory/items"
import { MAIN_OPENED_EVENT } from "@/lib/findInPage"
import { cancelInteraction, interactionPainted, startInteraction, type InteractionName } from "@/lib/perf"
import { ITEM_KINDS } from "./itemKinds"
import { TabStripContext, filesOfTabs, frontTab, nextTab, opensBesideWorkbench, parseSavedTabs, relocatedTab, renamedTab, tabAfterClosing, tabShowingItem, tabsAfterRemoval, texBufferShown, texProjectTab, type OpenTabs, type TabPeek, type TabStripValue } from "./tabs"
import { WORKSPACE_SWITCH_MS, useWorkspaceSwitch } from "./useWorkspaceSwitch"

interface TabManagerProps {
  /** Rendered once per tab inside that tab's `TabContext`, from the first time the tab is shown. */
  children: React.ReactNode
  /** The app's chrome, rendered once inside the `TabContext` of the tab in front. Gets the tab stack to place. */
  chrome?: (stack: React.ReactNode) => React.ReactNode
  onTabsChange?: (tabs: Tab[]) => void
  /** The user closes tab `id`, which still exists. Not called for a tab that goes because its file is deleted. */
  onCloseTab?: (id: string) => void
  /** Ids of the tabs whose content also shows outside them, joined by spaces: they are mounted and nothing opened replaces what they show. */
  busyTabs?: string
  onActiveTabChange?: (tab: Tab) => void
  /** Called once at startup, when `ref` holds the tabs of the last page load, also when none were stored. */
  onTabsRestored?: () => void
  defaultConfig?: TabConfig
  /** Store the unsaved text of the Markdown file at `path` before its tab shows something else. False keeps the file in its tab. */
  saveMarkdown?: (path: string) => Promise<boolean>
  ref?: React.Ref<TabManagerHandle>
}

export interface TabManagerHandle {
  switchToTab: (tabId: string) => void
  getTabs: () => Tab[]
  openTab: (tab: Tab) => void
  /** Show the chat in the tab `tabId`, by default the one in front. */
  showChat: (historyFile: string, tabId?: string) => void
  showItem: (item: WorkspaceItem) => void
  /** Make the agent thread in front the chat of the workbench document in tab `tabId`. Without such a thread in front nothing changes. */
  attachDocument: (tabId: string) => void
  relocateHistories: (newPathByOldPath: ReadonlyMap<string, string>) => void
  /** Point every tab of project `oldSlug` at `newSlug`: files reload from the moved keys, a chat keeps its messages. */
  relocateProject: (oldSlug: string, newSlug: string) => void
  /** Point every tab holding the file `oldPath` at `newPath` and its project, a workbench file keeps its editor session. */
  relocateDocument: (oldPath: string, newPath: string) => void
}

const INITIAL_TAB: Tab = nextTab()

/** The Markdown file whose editor `tab` holds, also behind its chat. */
function markdownHeldBy({ workspaceItem }: Tab): string | null {
  return workspaceItem?.kind === "workbench" && workbenchKindOf(workspaceItem.path) === "markdown" ? workspaceItem.path : null
}

const SAVED_TABS_KEY = sessionKey("gigachad:tabs")

/** Keep the peeked tab inside `root` over `slot`, scaled down from its full size, wherever the slot moves, until the peek ends. */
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
      container.style.borderRadius = `${PICKER_PANEL_RADIUS_PX / scale}px`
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

/** The tabs that were in front or previewed so far. */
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

/** The waits that opening something in a tab starts. Each opening cancels them, as the user left what an earlier one opened. */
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

/** Start the interaction of the chat, file, diff or board `tab` shows. Other items have no view that would end one. */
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

/** Start recording what the user waits for when `next` comes to the front of the tabs open until now. */
function startOpening(next: Tab, { tabs, activeId }: OpenTabs) {
  const previous = tabs.find((tab) => tab.id === next.id)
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

function tabActions(id: string, updateTab: UpdateTab, replaceItem: ReplaceItem): TabActions {
  return {
    updateConfig: (config) => updateTab(id, (t) => ({ config: { ...t.config, ...config } })),
    setWorkspaceItem: (workspaceItem) => replaceItem(id, workspaceItem),
    // Without `openedFrom`: the tab is a chat of its own from here on
    hideItem: () => updateTab(id, (t) => ({ itemHidden: true, openedFrom: undefined, projectSlug: chatProjectOf(t) })),
    dropItem: () => updateTab(id, (t) => ({ workspaceItem: null, itemHidden: false, openedFrom: undefined, projectSlug: chatProjectOf(t) })),
    setHistoryFile: (historyFile) => updateTab(id, () => ({ historyFile })),
    setTitle: (title) => updateTab(id, () => ({ title })),
  }
}

/** Provides one tab's state and actions to its content. `tab.id` must stay the same for its lifetime. */
function TabScope({ tab, isActive, updateTab, replaceItem, children }: {
  tab: Tab
  isActive: boolean
  updateTab: UpdateTab
  replaceItem: ReplaceItem
  children: React.ReactNode
}) {
  // One stable set: consumers list the actions as effect dependencies
  const [actions] = useState(() => tabActions(tab.id, updateTab, replaceItem))
  return <TabProvider tab={tab} isActive={isActive} actions={actions}>{children}</TabProvider>
}

/** Provides the tab in front, whichever it is, to the app's chrome. */
function ActiveTabScope({ tab, updateTab, replaceItem, children }: {
  tab: Tab
  updateTab: UpdateTab
  replaceItem: ReplaceItem
  children: React.ReactNode
}) {
  const actions = useMemo(() => tabActions(tab.id, updateTab, replaceItem), [tab.id, updateTab, replaceItem])
  const value = useMemo<TabContextValue>(() => ({ tab, isActive: true, ...actions }), [tab, actions])
  return <ChromeTabContext.Provider value={value}>{children}</ChromeTabContext.Provider>
}

export function TabManager({ children, chrome, busyTabs = "", onTabsChange, onCloseTab, onActiveTabChange, onTabsRestored, defaultConfig = DEFAULT_TAB_CONFIG, saveMarkdown, ref }: TabManagerProps) {
  const [openTabs] = useState(() => createStore<OpenTabs>({ tabs: [INITIAL_TAB], activeId: INITIAL_TAB.id }))
  const open = useStore(openTabs)
  const { tabs, activeId } = open
  const front = frontTab(open)
  const { phaseOf, isShown, onAnimationEnd } = useWorkspaceSwitch(activeId)
  const [peek, setPeek] = useState<TabPeek | null>(null)
  const rootRef = useRef<HTMLDivElement>(null)
  const onTabsChangeRef = useRef(onTabsChange)
  useEffect(() => { onTabsChangeRef.current = onTabsChange }, [onTabsChange])
  // Restored after hydration, the server renders the initial tab. The ref survives Strict Mode's effect replay, which would restore the initial tab saved meanwhile
  const restored = useRef(false)
  const [areTabsRestored, setAreTabsRestored] = useState(false)
  useLayoutEffect(() => {
    if (restored.current) return
    restored.current = true
    setAreTabsRestored(true)
    const saved = parseSavedTabs(window.sessionStorage.getItem(SAVED_TABS_KEY))
    if (saved) openTabs.set(saved)
  }, [openTabs])
  useEffect(() => {
    if (restored.current) window.sessionStorage.setItem(SAVED_TABS_KEY, JSON.stringify(open))
  }, [open])

  // Announced once what the user opened is on the page
  const [openings, countOpening] = useReducer((count: number) => count + 1, 0)
  useEffect(() => { if (openings > 0) window.dispatchEvent(new Event(MAIN_OPENED_EVENT)) }, [openings])
  /** Call for what the user opens, before the tabs change; not for what the app restores, moves or removes. */
  const recordOpening = useCallback((next: Tab) => {
    startOpening(next, openTabs.get())
    countOpening()
  }, [openTabs])
  useEffect(() => interactionPainted("switch_tab", "shown", { key: activeId }), [activeId])

  const changeTabs = useCallback((change: (tab: Tab) => Tab) => {
    const current = openTabs.get()
    openTabs.set({ ...current, tabs: current.tabs.map(change) })
  }, [openTabs])

  const updateTab = useCallback((id: string, patch: (tab: Tab) => Partial<Tab>) => {
    changeTabs((tab) => tab.id === id ? { ...tab, ...patch(tab) } : tab)
  }, [changeTabs])

  /** Bring the open tab `next.id` to the front, looking like `next`. */
  const bringToFront = useCallback((next: Tab) => {
    recordOpening(next)
    const current = openTabs.get()
    // The same list on a mere switch, so nothing that follows the tabs runs
    const isUnchanged = current.tabs.includes(next)
    openTabs.set({ tabs: isUnchanged ? current.tabs : current.tabs.map((tab) => tab.id === next.id ? next : tab), activeId: next.id })
  }, [openTabs, recordOpening])

  const switchToTab = useCallback((id: string) => {
    const next = openTabs.get().tabs.find((tab) => tab.id === id)
    if (next) bringToFront(next)
  }, [openTabs, bringToFront])

  const addInFront = useCallback((added: Tab) => {
    recordOpening(added)
    openTabs.set({ tabs: [...openTabs.get().tabs, added], activeId: added.id })
  }, [openTabs, recordOpening])

  const openInNewTab = useCallback((patch: Partial<Tab>) => {
    addInFront({ ...nextTab(defaultConfig), ...patch })
  }, [addInFront, defaultConfig])

  const replaceItem = useCallback((id: string, item: WorkspaceItem) => {
    const current = openTabs.get()
    if (current.activeId === id) {
      const former = frontTab(current)
      const next = { ...former, ...showingItem(item) }
      const formerItem = shownItem(former)
      // The same item with another chat session, or a new thread's first message, opens nothing
      if (formerItem?.kind === item.kind && formerItem.path === item.path) startOpening(next, current)
      else recordOpening(next)
    }
    updateTab(id, () => showingItem(item))
  }, [openTabs, recordOpening, updateTab])

  /** Counts what the user picked to show: a later pick cancels a replacement that still waits. */
  const lastPick = useRef(0)
  /** Run `replace`, which ends what `tab` holds, once its Markdown text is stored. Text that cannot be stored keeps its tab, `openBeside` then runs instead. */
  const replaceOnceSaved = useCallback((tab: Tab, replace: () => void, openBeside: () => void) => {
    const pick = lastPick.current
    const markdown = markdownHeldBy(tab)
    if (markdown === null || !saveMarkdown) return replace()
    const { activeId } = openTabs.get()
    void saveMarkdown(markdown).then((isSaved) => {
      const current = openTabs.get()
      const latest = current.tabs.find(({ id }) => id === tab.id)
      const hasUserMovedOn = pick !== lastPick.current || current.activeId !== activeId
      if (hasUserMovedOn || !latest || markdownHeldBy(latest) !== markdown) return
      if (isSaved) replace()
      else openBeside()
    })
  }, [openTabs, saveMarkdown])

  useImperativeHandle(ref, () => ({
    switchToTab,
    getTabs: () => openTabs.get().tabs,
    openTab: (tab: Tab) => addInFront({ ...tab, chatProjectSlug: tab.projectSlug }),
    showChat: (historyFile, tabId = openTabs.get().activeId) => {
      lastPick.current += 1
      if (busyTabs.split(" ").includes(tabId)) {
        openInNewTab({ historyFile, projectSlug: parseHistoryFile(historyFile).slug })
        return
      }
      const show = () => {
        const currentFront = frontTab(openTabs.get())
        if (currentFront.id === tabId) recordOpening({ ...currentFront, historyFile, itemHidden: true })
        updateTab(tabId, (tab) => ({
          projectSlug: parseHistoryFile(historyFile).slug,
          openedFrom: undefined,
          ...(tab.historyFile !== historyFile ? {
            historyFile, chatId: crypto.randomUUID(), title: null, workspaceItem: null, itemHidden: false,
            config: { ...tab.config, tools: null },
          } : { itemHidden: true }),
        }))
      }
      const target = openTabs.get().tabs.find(({ id }) => id === tabId)
      if (!target || target.historyFile === historyFile) show()
      else replaceOnceSaved(target, show, () => openInNewTab({ historyFile, projectSlug: parseHistoryFile(historyFile).slug }))
    },
    showItem: (item) => {
      lastPick.current += 1
      const current = openTabs.get()
      const currentFront = frontTab(current)
      const holder = tabShowingItem(current.tabs, item, current.activeId)
      if (holder) {
        // The tab's own item, not `item`: it knows its chat session and editor session
        const held = holder.workspaceItem
        const shown = held && holder.itemHidden ? { ...holder, itemHidden: false, projectSlug: held.projectSlug } : holder
        // A canvas goes into the sidebar beside what it was called from last
        const isCanvasCalled = item.kind === "canvas" && holder.openedFrom && holder.id !== current.activeId
        bringToFront(isCanvasCalled ? { ...shown, openedFrom: current.activeId } : shown)
        returnClosedView(holder.id)
        return
      }
      if (opensBesideWorkbench(currentFront, item)) {
        openInNewTab({ ...showingItem(item), chatProjectSlug: item.projectSlug })
        return
      }
      const texProject = texProjectTab(current.tabs, item, current.activeId)
      if (texProject) {
        bringToFront(texBufferShown(texProject, item.path))
        returnClosedView(texProject.id)
        return
      }
      // A canvas replaces only another one: its ledge leads back to what it was opened over
      const isCanvasOverOther = item.kind === "canvas" && currentFront.workspaceItem !== null && currentFront.workspaceItem.kind !== "canvas"
      const isDocumentOverAgent = item.kind === "workbench" && piThreadOf(currentFront) !== null
      const isTabBusy = busyTabs.split(" ").includes(current.activeId)
      if (isTabBusy && item.kind !== "canvas") {
        openInNewTab({ ...showingItem(item), chatProjectSlug: item.projectSlug })
        return
      }
      if (isTabBusy || isCanvasOverOther || isDocumentOverAgent) {
        openInNewTab({ ...showingItem(item), chatProjectSlug: item.projectSlug, openedFrom: current.activeId })
        return
      }
      const held = currentFront.workspaceItem
      const isSameArchitecture = item.kind === "architecture" && held?.kind === "architecture" && held.projectSlug === item.projectSlug
      replaceOnceSaved(currentFront, () => {
        recordOpening({ ...currentFront, ...showingItem(item) })
        // The held item of the same architecture names the system it shows
        updateTab(current.activeId, () => ({ ...showingItem(item), workspaceItem: isSameArchitecture ? held : item }))
      }, () => openInNewTab({ ...showingItem(item), chatProjectSlug: item.projectSlug }))
    },
    attachDocument: (tabId) => {
      const currentFront = frontTab(openTabs.get())
      const threadId = piThreadOf(currentFront)
      if (!threadId || currentFront.id === tabId) return
      updateTab(tabId, ({ workspaceItem }) => (
        workspaceItem?.kind === "workbench" ? { workspaceItem: { ...workspaceItem, chat: { sessionId: threadId } } } : {}
      ))
    },
    relocateHistories: (newPathByOldPath) => changeTabs((tab) => {
      const historyFile = tab.historyFile ? newPathByOldPath.get(tab.historyFile) : undefined
      return historyFile ? {
        ...tab, historyFile,
        projectSlug: shownItem(tab) === null ? parseHistoryFile(historyFile).slug : tab.projectSlug,
      } : tab
    }),
    relocateProject: (oldSlug, newSlug) => changeTabs((tab) => relocatedTab(tab, oldSlug, newSlug)),
    relocateDocument: (oldPath, newPath) => changeTabs((tab) => renamedTab(tab, oldPath, newPath)),
  }), [openTabs, changeTabs, updateTab, bringToFront, switchToTab, addInFront, openInNewTab, recordOpening, replaceOnceSaved, busyTabs])

  useEffect(() => {
    onTabsChangeRef.current?.(tabs)
  }, [tabs])

  const closeRemoved = useEffectEvent((path: string) => {
    const current = openTabs.get()
    const next = tabsAfterRemoval(current.tabs, path, current.activeId, () => nextTab(defaultConfig))
    if (next.tabs !== current.tabs) openTabs.set(next)
  })
  useEffect(() => onFileRemoval((path) => closeRemoved(path)), [])

  // Editors keep state that their unmount does not end, e.g. a notebook's kernel: they end it once no tab holds the file
  const heldFiles = useRef<Set<string> | null>(null)
  useEffect(() => {
    const held = filesOfTabs(tabs)
    for (const path of heldFiles.current ?? held) if (!held.has(path)) announceFileClosed(path)
    heldFiles.current = held
  }, [tabs])

  useEffect(() => { onActiveTabChange?.(front) }, [front, onActiveTabChange])

  // After the effects above, so the listener finds the restored tabs and the one in front already reported
  const announceRestoredTabs = useEffectEvent(() => onTabsRestored?.())
  useEffect(() => { if (areTabsRestored) announceRestoredTabs() }, [areTabsRestored])

  const addTab = useCallback(({ activate = true }: { activate?: boolean } = {}) => {
    const current = openTabs.get()
    const { projectSlug } = frontTab(current)
    const added = { ...nextTab(defaultConfig), projectSlug, chatProjectSlug: projectSlug }
    if (activate) addInFront(added)
    else openTabs.set({ ...current, tabs: [...current.tabs, added] })
    return added.id
  }, [openTabs, addInFront, defaultConfig])

  // Closing the last tab leaves a fresh chat, the start page
  const closeTab = useCallback((id: string) => {
    onCloseTab?.(id)
    const current = openTabs.get()
    const remaining = current.tabs.filter((tab) => tab.id !== id)
    if (id !== current.activeId) {
      openTabs.set({ ...current, tabs: remaining })
      return
    }
    const next = tabAfterClosing(current.tabs, id) ?? nextTab(defaultConfig)
    recordOpening(next)
    openTabs.set({ tabs: remaining.length > 0 ? remaining : [next], activeId: next.id })
  }, [openTabs, recordOpening, defaultConfig, onCloseTab])

  const cycleTab = useCallback((delta: 1 | -1) => {
    const current = openTabs.get()
    const index = current.tabs.indexOf(frontTab(current))
    switchToTab(current.tabs[(index + delta + current.tabs.length) % current.tabs.length].id)
  }, [openTabs, switchToTab])

  useEventListener("document", "keydown", (e) => {
    if (e.altKey && e.key === "t") {
      e.preventDefault()
      addTab()
    }
    if (e.altKey && e.key === "w") {
      e.preventDefault()
      closeTab(openTabs.get().activeId)
    }
    if (e.key === "Tab" && !e.altKey && !e.ctrlKey && !e.metaKey) {
      const target = e.target as HTMLElement
      if (!isEditableTarget(target) && !target.closest("[data-file-tree]")) {
        e.preventDefault()
        cycleTab(e.shiftKey ? -1 : 1)
      }
    }
  })

  // The frontmost tab shows itself, a closed one nothing
  const peekedTabId = peek && peek.id !== activeId && tabs.some((tab) => tab.id === peek.id) ? peek.id : null
  usePeekOverSlot(rootRef, peekedTabId, peek?.slot ?? null)
  const openedTabs = useOpenedTabs(activeId, peekedTabId)
  const activityAt = useRef(new Map<string, number>())
  const markActivity = useCallback((id: string) => { activityAt.current.set(id, Date.now()) }, [])

  const strip = useMemo<TabStripValue>(() => ({
    tabs,
    activityAt: (id) => activityAt.current.get(id) ?? 0,
    activeTabId: activeId,
    select: switchToTab,
    close: closeTab,
    add: addTab,
    peek: setPeek,
    stackAspect: () => {
      const box = rootRef.current
      return box && box.offsetHeight > 0 ? box.offsetWidth / box.offsetHeight : undefined
    },
  }), [tabs, activeId, closeTab, addTab, switchToTab])

  const stack = (
    <div ref={rootRef} data-tab-stack className="relative h-full min-w-0 flex-1" style={{ "--workspace-switch-duration": `${WORKSPACE_SWITCH_MS}ms` } as React.CSSProperties}>
      {tabs.map((tab) => (
        <div
          key={tab.id}
          className="workspace-tab absolute inset-0 h-full"
          data-phase={tab.id === peekedTabId ? "peek" : phaseOf(tab.id)}
          aria-hidden={tab.id !== activeId}
          inert={tab.id !== activeId}
          onAnimationEnd={(event) => onAnimationEnd(tab.id, event.animationName)}
          style={{ display: isShown(tab.id) || tab.id === peekedTabId ? undefined : "none" }}
        >
          {(openedTabs.has(tab.id) || busyTabs.split(" ").includes(tab.id)) && (
            <TabScope key={tab.chatId} tab={tab} isActive={tab.id === activeId} updateTab={updateTab} replaceItem={replaceItem}>
              {children}
            </TabScope>
          )}
        </div>
      ))}
    </div>
  )

  return (
    <TabStripContext.Provider value={strip}>
      <ShowTabContext.Provider value={switchToTab}><CloseTabContext.Provider value={closeTab}><TabActivityContext.Provider value={markActivity}>
        <TabPeekContext.Provider value={peekedTabId}>
          {chrome ? <ActiveTabScope tab={front} updateTab={updateTab} replaceItem={replaceItem}>{chrome(stack)}</ActiveTabScope> : stack}
        </TabPeekContext.Provider>
      </TabActivityContext.Provider></CloseTabContext.Provider></ShowTabContext.Provider>
    </TabStripContext.Provider>
  )
}
