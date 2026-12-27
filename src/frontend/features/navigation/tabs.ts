// Pure tab logic of the tab manager: new tabs, follow-ups to project renames and file moves, which open tab already shows an
// item, saved tabs across a reload, and the labels and locations the tab strip and pickers show.
// - A Pi item counts as shown by a tab holding the same thread, or (a tab persisted before agent threads) the same legacy session
// - Works with TabManager (navigation) and TabContext (the tab and item shapes)
import { createContext } from "react"
import { DEFAULT_TAB_CONFIG, type TabConfig } from "@/contexts/SettingsContext"
import { chatProjectOf, showingItem, shownItem, type Tab, type WorkspaceItem } from "@/contexts/TabContext"
import { holdsFile, ITEM_KINDS, type ShownName } from "@/features/navigation/itemKinds"
import { relocatedWorkbenchPath, workbenchKindOf } from "@/lib/domain/workbench"
import { baseName, isInside, kindOf } from "@/lib/paths"

/** A fresh chat tab with `config` over the default tab config. */
export function nextTab(config?: Partial<TabConfig>): Tab {
  return { id: `tab-${crypto.randomUUID()}`, chatId: crypto.randomUUID(), historyFile: null, title: null, config: { ...DEFAULT_TAB_CONFIG, ...config }, projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false }
}

/** `tab` with its project references moved from `oldSlug` to `newSlug`, or `tab` itself when it has none. A file in the project's workbench folder moves with it. Reads the held item, shown or not. */
export function relocatedTab(tab: Tab, oldSlug: string, newSlug: string): Tab {
  const relocate = (path: string, prefix: string) => path.startsWith(`${prefix}${oldSlug}/`) ? `${prefix}${newSlug}${path.slice(prefix.length + oldSlug.length)}` : path
  const historyFile = tab.historyFile && relocate(tab.historyFile, "")
  const item = tab.workspaceItem
  const itemInProject = item?.projectSlug === oldSlug
  // A moved project folder remounts its workbench file, so the old editor session key no longer applies.
  const movedItem = item && {
    ...item,
    sessionKey: undefined,
    projectSlug: itemInProject ? newSlug : item.projectSlug,
    path: relocatedWorkbenchPath(itemInProject ? relocate(relocate(item.path, "project/"), "graph/") : item.path, oldSlug, newSlug),
  }
  const itemMoved = itemInProject || (!!item && movedItem?.path !== item.path)
  const isInProject = tab.projectSlug === oldSlug || tab.chatProjectSlug === oldSlug
  if (!isInProject && historyFile === tab.historyFile && !itemMoved) return tab
  return {
    ...tab,
    historyFile,
    projectSlug: tab.projectSlug === oldSlug ? newSlug : tab.projectSlug,
    chatProjectSlug: tab.chatProjectSlug === oldSlug ? newSlug : tab.chatProjectSlug,
    workspaceItem: itemMoved ? movedItem : item,
  }
}

/** The project that stores the file `path`, null for a loose note. A file on disk names none and stays in `currentSlug`. */
export function projectOfMovedFile(path: string, currentSlug: string | null): string | null {
  if (path.startsWith("note/")) return null
  return /^project\/([^/]+)\//.exec(path)?.[1] ?? currentSlug
}

/**
 * `tab` with its file item moved from `oldPath` to `newPath` by a rename or a move, or `tab` itself. Reads the held item, shown or not.
 *
 * - The item takes the project of `newPath`: editors save by project and file name. The tab takes it too unless its chat covers the item
 * - A workbench item keeps its editor session; a view names itself again once it shows
 */
export function renamedTab(tab: Tab, oldPath: string, newPath: string): Tab {
  const item = tab.workspaceItem
  if (!item || item.path !== oldPath || !holdsFile(item)) return tab
  const sessionKey = item.kind === "workbench" ? { sessionKey: item.sessionKey ?? oldPath } : {}
  const movedItem = { ...item, path: newPath, projectSlug: projectOfMovedFile(newPath, item.projectSlug), viewName: undefined, ...sessionKey }
  return { ...tab, projectSlug: tab.itemHidden ? tab.projectSlug : movedItem.projectSlug, workspaceItem: movedItem }
}

/** The tab to show LaTeX file `item` in as another buffer: a workbench tab whose project folder holds it, the active one first. Reads the held item, shown or not. */
export function texProjectTab(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined {
  if (item.kind !== "workbench" || workbenchKindOf(item.path) !== "latex") return undefined
  const holdsItem = ({ workspaceItem }: Tab) =>
    workspaceItem?.kind === "workbench" && !!workspaceItem.texFolder && isInside(item.path, workspaceItem.texFolder)
  return tabs.find((tab) => tab.id === activeId && holdsItem(tab)) ?? tabs.find(holdsItem)
}

/** `tab` showing the file at `path` as another buffer of its workbench item: the editor session, chat and project folder carry on. */
export function texBufferShown(tab: Tab, path: string): Tab {
  const item = tab.workspaceItem
  if (!item) return tab
  return { ...tab, ...showingItem({ ...item, path, sessionKey: item.sessionKey ?? item.path }) }
}

/** Whether `item` opens in a new tab, not in `active`: an image from a LaTeX workbench tab, so its Neovim session and unsaved buffers survive. */
export function opensBesideWorkbench(active: Tab | undefined, item: WorkspaceItem): boolean {
  const shown = active && shownItem(active)
  return item.kind === "document" && kindOf(item.path) === "image" && shown?.kind === "workbench" && workbenchKindOf(shown.path) === "latex"
}

/** The Pi item's thread, or for a tab persisted before agent threads its legacy session; null for a new thread's launcher. */
function piTargetOf(item: WorkspaceItem): { threadId: string } | { sessionId: string } | null {
  if (item.kind !== "pi" || !item.pi) return null
  if (item.pi.threadId) return { threadId: item.pi.threadId }
  return item.pi.sessionId ? { sessionId: item.pi.sessionId } : null
}

function isSamePiTarget(item: WorkspaceItem | null, target: { threadId: string } | { sessionId: string }): boolean {
  if (item?.kind !== "pi") return false
  return "threadId" in target ? item.pi?.threadId === target.threadId : item.pi?.sessionId === target.sessionId
}

/** The tab already showing file, plugin or Pi thread `item`, the active one first: opening it again switches there instead of duplicating it. Reads the held item, shown or not. */
export function tabShowingItem(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined {
  const piTarget = piTargetOf(item)
  const isPlugin = item.kind === "plugin"
  const isView = item.kind === "view"
  if (!piTarget && !isPlugin && !isView && !holdsFile(item)) return undefined
  const shows = ({ workspaceItem }: Tab) => workspaceItem?.kind === item.kind
    && (piTarget ? isSamePiTarget(workspaceItem, piTarget) : workspaceItem.path === item.path && (!isPlugin || workspaceItem.projectSlug === item.projectSlug) && workspaceItem.view === item.view)
  return tabs.find((tab) => tab.id === activeId && shows(tab)) ?? tabs.find(shows)
}

/** Open tabs saved across a reload of this browser tab. */
export interface SavedTabs { tabs: Tab[]; activeId: string }

/** `tab` with its chat's project, which a tab saved by an older build lacks: only its file, else the tab, still tells it. */
function withChatProject(tab: Tab): Tab {
  if (tab.chatProjectSlug !== undefined) return tab
  const chatProjectSlug = chatProjectOf({ ...tab, chatProjectSlug: tab.projectSlug })
  return { ...tab, chatProjectSlug, projectSlug: shownItem(tab) ? tab.projectSlug : chatProjectSlug }
}

const isOldScratch = (item: WorkspaceItem | null) => (item?.kind as string | undefined) === "scratch"

/** The tabs `raw` (a `JSON.stringify(SavedTabs)`) holds with current config defaults, or null when it holds none or is malformed. */
export function parseSavedTabs(raw: string | null): SavedTabs | null {
  if (!raw) return null
  try {
    const saved = JSON.parse(raw) as Partial<SavedTabs>
    if (!Array.isArray(saved.tabs)) return null
    // Another build's tab of a kind this one does not know (an older one's omp or learn): nothing shows it
    // or of the unsaved canvas an older build had: `storeOldScratch` keeps that one, the tab goes on with its chat
    const kept = (saved.tabs as (Tab & { appMode?: string })[]).filter((tab) => tab.appMode !== "omp" && (!tab.workspaceItem || isOldScratch(tab.workspaceItem) || Object.hasOwn(ITEM_KINDS, tab.workspaceItem.kind)))
    const tabs = kept.map(({ appMode, ...tab }): Tab => {
      // An older build's tab: `appMode` named its surface, "chat" over an item hid it
      const workspaceItem = isOldScratch(tab.workspaceItem) ? null : tab.workspaceItem
      const itemHidden = tab.itemHidden ?? (appMode === "chat" && workspaceItem !== null)
      return withChatProject({ ...tab, config: { ...DEFAULT_TAB_CONFIG, ...tab.config }, workspaceItem, itemHidden })
    })
    if (tabs.length === 0) return null
    return { tabs, activeId: tabs.some((tab) => tab.id === saved.activeId) ? saved.activeId! : tabs[0].id }
  } catch {
    return null
  }
}

/** The paths of the files `tabs` hold: a tab holds its file item's file whether or not its editor is open, until the tab closes or takes another item. Reads the held item, shown or not. */
export function filesOfTabs(tabs: readonly Tab[]): Set<string> {
  const files = new Set<string>()
  for (const { workspaceItem } of tabs) {
    if (workspaceItem && holdsFile(workspaceItem)) files.add(workspaceItem.path)
  }
  return files
}

/** Whether `tab` shows the deleted `path` (a file or a folder): its file item lies inside it, or it is a workbench of a LaTeX project folder inside it. */
export function showsRemoved(tab: Tab, path: string): boolean {
  const item = tab.workspaceItem
  if (!item || !holdsFile(item)) return false
  return isInside(item.path, path) || (item.kind === "workbench" && !!item.texFolder && isInside(item.texFolder, path))
}

/**
 * `tabs` without the ones showing the deleted `path`, and the tab to show: `activeId` while it stays, else the nearest remaining tab before it, else the first.
 * A tab holding it hidden behind its chat stays and lets go of it. Every tab gone leaves `fresh` alone.
 */
export function tabsAfterRemoval(tabs: Tab[], path: string, activeId: string, fresh: () => Tab): { tabs: Tab[]; activeId: string } {
  // An empty or root path names no file, every tab would close
  if (path.replace(/\/+$/, "") === "") return { tabs, activeId }
  if (!tabs.some((tab) => showsRemoved(tab, path))) return { tabs, activeId }
  const kept = tabs.map((tab) => tab.itemHidden && showsRemoved(tab, path) ? { ...tab, workspaceItem: null, itemHidden: false } : tab)
  const remaining = kept.filter((tab) => !showsRemoved(tab, path))
  if (remaining.length === 0) {
    const replacement = fresh()
    return { tabs: [replacement], activeId: replacement.id }
  }
  if (remaining.some((tab) => tab.id === activeId)) return { tabs: remaining, activeId }
  const before = kept.slice(0, kept.findIndex((tab) => tab.id === activeId)).findLast((tab) => remaining.includes(tab))
  return { tabs: remaining, activeId: (before ?? remaining[0]).id }
}

/** Id of the tab that takes over when `id` closes: the one before it, else the new first tab. */
export function tabAfterClosing(tabs: Tab[], id: string): string {
  const remaining = tabs.filter((tab) => tab.id !== id)
  const origin = tabs.find((tab) => tab.id === id)?.openedFrom
  if (origin && remaining.some((tab) => tab.id === origin)) return origin
  return remaining[Math.max(0, tabs.findIndex((tab) => tab.id === id) - 1)]?.id ?? ""
}

/** Describe the visible surface, not a background item retained by the tab; `shownName` resolves project display names. */
export function tabLocation(tab: Tab, shownName: ShownName) {
  const item = shownItem(tab)
  if (item) return ITEM_KINDS[item.kind].location(item, { title: tab.title, shownName })
  return { category: "chats", file: tab.title ?? (tab.historyFile ? baseName(tab.historyFile) : "New chat") }
}

/** Activity description of `tab` for screen readers; a chat shows its latest mode label. */
export function tabLabel(tab: Tab, modeLabel: string | undefined, shownName: ShownName): string {
  const item = shownItem(tab)
  return item ? ITEM_KINDS[item.kind].label(item, { title: tab.title, shownName }) : modeLabel || "Chat"
}

/** The tab the tab picker previews and the box in its card the tab is scaled into. */
export interface TabPeek {
  id: string
  slot: HTMLElement
}

/** Tab state and actions shared by the top bar's tab picker. */
export interface TabStripValue {
  tabs: Tab[]
  activeTabId: string
  /** When the user last worked in the tab in this session (ms, `useMarkTabActivity`), 0 if never. */
  activityAt: (id: string) => number
  /** Activity description shown in each tab's preview. */
  labelOf: (tab: Tab) => string
  isLoading: (tab: Tab) => boolean
  select: (id: string) => void
  close: (id: string) => void
  /** Open a fresh chat tab in the current one's project, frontmost unless `activate` is false. Returns its id. */
  add: (options?: { activate?: boolean }) => string
  /** Preview a background tab scaled into `slot`, null ends the preview. */
  peek: (peek: TabPeek | null) => void
  /** Width over height of the area a tab fills, undefined before layout: what a tab's preview is shaped like. */
  stackAspect: () => number | undefined
}
export const TabStripContext = createContext<TabStripValue | null>(null)
