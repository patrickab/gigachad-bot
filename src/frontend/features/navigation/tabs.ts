// The rules of the open tabs as pure functions: which tab shows an item, how tabs follow moved and deleted files, how they are
// named, and how saved ones are read. A tab holds its item also while its chat covers it; the rules read the held item.
import { createContext } from "react"
import { DEFAULT_TAB_CONFIG, type TabConfig } from "@/contexts/SettingsContext"
import { chatProjectOf, showingItem, shownItem, type Tab, type WorkspaceItem } from "@/contexts/TabContext"
import { holdsFile, ITEM_KINDS, type ShownName } from "@/features/navigation/itemKinds"
import { relocatedWorkbenchPath, workbenchKindOf } from "@/lib/domain/workbench"
import { baseName, isInside, kindOf } from "@/lib/paths"

/** The open tabs, one of them in front. */
export interface OpenTabs { tabs: Tab[]; activeId: string }

export const frontTab = ({ tabs, activeId }: OpenTabs): Tab => tabs.find((tab) => tab.id === activeId)!

/** A fresh chat tab with `config` over the default tab config. */
export function nextTab(config?: Partial<TabConfig>): Tab {
  return { id: `tab-${crypto.randomUUID()}`, chatId: crypto.randomUUID(), historyFile: null, title: null, config: { ...DEFAULT_TAB_CONFIG, ...config }, projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false }
}

/** `tab` after project `oldSlug` became `newSlug`, files in the project's workbench folder included; `tab` itself when nothing of it is in the project. */
export function relocatedTab(tab: Tab, oldSlug: string, newSlug: string): Tab {
  const relocate = (path: string, prefix: string) => path.startsWith(`${prefix}${oldSlug}/`) ? `${prefix}${newSlug}${path.slice(prefix.length + oldSlug.length)}` : path
  const historyFile = tab.historyFile && relocate(tab.historyFile, "")
  const item = tab.workspaceItem
  const itemInProject = item?.projectSlug === oldSlug
  // The workbench file mounts anew from its moved folder, the old editor session does not carry on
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

/** The project that stores the file `path`, null for a loose note, `currentSlug` for a file on disk. */
export function projectOfMovedFile(path: string, currentSlug: string | null): string | null {
  if (path.startsWith("note/")) return null
  return /^project\/([^/]+)\//.exec(path)?.[1] ?? currentSlug
}

/**
 * `tab` after the file `oldPath` moved to `newPath`, `tab` itself when it does not hold it.
 *
 * - The item takes the project of `newPath`, the tab too unless its chat covers the item
 * - A workbench item keeps its editor session
 */
export function renamedTab(tab: Tab, oldPath: string, newPath: string): Tab {
  const item = tab.workspaceItem
  if (!item || item.path !== oldPath || !holdsFile(item)) return tab
  const sessionKey = item.kind === "workbench" ? { sessionKey: item.sessionKey ?? oldPath } : {}
  const movedItem = { ...item, path: newPath, projectSlug: projectOfMovedFile(newPath, item.projectSlug), viewName: undefined, ...sessionKey }
  return { ...tab, projectSlug: tab.itemHidden ? tab.projectSlug : movedItem.projectSlug, workspaceItem: movedItem }
}

/** The workbench tab whose LaTeX project holds the file `item`, the active one first. It shows the file as another buffer. */
export function texProjectTab(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined {
  if (item.kind !== "workbench" || workbenchKindOf(item.path) !== "latex") return undefined
  const holdsItem = ({ workspaceItem }: Tab) =>
    workspaceItem?.kind === "workbench" && !!workspaceItem.texFolder && isInside(item.path, workspaceItem.texFolder)
  return tabs.find((tab) => tab.id === activeId && holdsItem(tab)) ?? tabs.find(holdsItem)
}

/** `tab` showing the file at `path` in its workbench, whose editor session, chat and project folder carry on. */
export function texBufferShown(tab: Tab, path: string): Tab {
  const item = tab.workspaceItem
  if (!item) return tab
  return { ...tab, ...showingItem({ ...item, path, sessionKey: item.sessionKey ?? item.path }) }
}

/** Whether `item` opens in a new tab instead of `active`: an image never replaces a LaTeX workbench, whose unsaved buffers would be lost. */
export function opensBesideWorkbench(active: Tab | undefined, item: WorkspaceItem): boolean {
  const shown = active && shownItem(active)
  return item.kind === "document" && kindOf(item.path) === "image" && shown?.kind === "workbench" && workbenchKindOf(shown.path) === "latex"
}

/** The Pi item's thread, or the session of a tab saved before agent threads existed; null for a thread not started yet. */
function piTargetOf(item: WorkspaceItem): { threadId: string } | { sessionId: string } | null {
  if (item.kind !== "pi" || !item.pi) return null
  if (item.pi.threadId) return { threadId: item.pi.threadId }
  return item.pi.sessionId ? { sessionId: item.pi.sessionId } : null
}

function isSamePiTarget(item: WorkspaceItem | null, target: { threadId: string } | { sessionId: string }): boolean {
  if (item?.kind !== "pi") return false
  return "threadId" in target ? item.pi?.threadId === target.threadId : item.pi?.sessionId === target.sessionId
}

/** The tab that holds the same file, plugin, view or Pi thread as `item`, the active one first. Undefined for items that may open twice. */
export function tabShowingItem(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined {
  const piTarget = piTargetOf(item)
  const isPlugin = item.kind === "plugin"
  const isView = item.kind === "view"
  if (!piTarget && !isPlugin && !isView && !holdsFile(item)) return undefined
  const shows = ({ workspaceItem }: Tab) => workspaceItem?.kind === item.kind
    && (piTarget ? isSamePiTarget(workspaceItem, piTarget) : workspaceItem.path === item.path && (!isPlugin || workspaceItem.projectSlug === item.projectSlug) && workspaceItem.view === item.view)
  return tabs.find((tab) => tab.id === activeId && shows(tab)) ?? tabs.find(shows)
}

/** `tab` with its chat's project, which a tab saved by an older build lacks. */
function withChatProject(tab: Tab): Tab {
  if (tab.chatProjectSlug !== undefined) return tab
  const chatProjectSlug = chatProjectOf({ ...tab, chatProjectSlug: tab.projectSlug })
  return { ...tab, chatProjectSlug, projectSlug: shownItem(tab) ? tab.projectSlug : chatProjectSlug }
}

const isOldScratch = (item: WorkspaceItem | null) => (item?.kind as string | undefined) === "scratch"

/** The tabs of `raw`, an `OpenTabs` as JSON that an older build may have saved. Null when it holds none or is malformed. */
export function parseSavedTabs(raw: string | null): OpenTabs | null {
  if (!raw) return null
  try {
    const saved = JSON.parse(raw) as Partial<OpenTabs>
    if (!Array.isArray(saved.tabs)) return null
    // Another build may have saved kinds this one cannot show. A tab with the old unsaved canvas goes on with its chat
    const isShowable = (item: WorkspaceItem | null) => !item || isOldScratch(item) || Object.hasOwn(ITEM_KINDS, item.kind)
    const kept = (saved.tabs as (Tab & { appMode?: string })[]).filter((tab) => tab.appMode !== "omp" && isShowable(tab.workspaceItem))
    const tabs = kept.map(({ appMode, ...tab }): Tab => {
      // Older builds saved `appMode` instead of `itemHidden`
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

/** The paths of the files `tabs` hold. */
export function filesOfTabs(tabs: readonly Tab[]): Set<string> {
  const files = new Set<string>()
  for (const { workspaceItem } of tabs) {
    if (workspaceItem && holdsFile(workspaceItem)) files.add(workspaceItem.path)
  }
  return files
}

/** Whether the file of `tab`, or its LaTeX project folder, is or lies inside the deleted `path`. */
export function showsRemoved(tab: Tab, path: string): boolean {
  const item = tab.workspaceItem
  if (!item || !holdsFile(item)) return false
  return isInside(item.path, path) || (item.kind === "workbench" && !!item.texFolder && isInside(item.texFolder, path))
}

/**
 * The open tabs after the file or folder `path` was deleted, the same `tabs` when none held it.
 *
 * - A tab that shows it closes, one that holds it behind its chat stays without it
 * - The next remaining tab before a closed front tab takes over, else the first, or a `fresh` one when none is left
 */
export function tabsAfterRemoval(tabs: Tab[], path: string, activeId: string, fresh: () => Tab): OpenTabs {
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

/** The tab that takes over when `id` closes: the one it was opened from, else the one before it, else the new first tab. Undefined when none is left. */
export function tabAfterClosing(tabs: Tab[], id: string): Tab | undefined {
  const closingIndex = tabs.findIndex((tab) => tab.id === id)
  const remaining = tabs.filter((tab) => tab.id !== id)
  const origin = remaining.find((tab) => tab.id === tabs[closingIndex]?.openedFrom)
  return origin ?? remaining[Math.max(0, closingIndex - 1)]
}

/** Category and name of what `tab` shows. */
export function tabLocation(tab: Tab, shownName: ShownName) {
  const item = shownItem(tab)
  if (item) return ITEM_KINDS[item.kind].location(item, { title: tab.title, shownName })
  return { category: "chats", file: tab.title ?? (tab.historyFile ? baseName(tab.historyFile) : "New chat") }
}

/** Activity description of `tab` for screen readers. `modeLabel` is the latest one a chat gave itself. */
export function tabLabel(tab: Tab, modeLabel: string | undefined, shownName: ShownName): string {
  const item = shownItem(tab)
  return item ? ITEM_KINDS[item.kind].label(item, { title: tab.title, shownName }) : modeLabel || "Chat"
}

/** The previewed tab and the box it is scaled into. */
export interface TabPeek {
  id: string
  slot: HTMLElement
}

/** What the tab picker shows of the open tabs and does with them. */
export interface TabStripValue {
  tabs: Tab[]
  activeTabId: string
  /** When the user last worked in the tab (ms since the epoch), 0 if not since the last reload. */
  activityAt: (id: string) => number
  labelOf: (tab: Tab) => string
  isLoading: (tab: Tab) => boolean
  select: (id: string) => void
  close: (id: string) => void
  /** Open a fresh chat tab in the current one's project, frontmost unless `activate` is false. Returns its id. */
  add: (options?: { activate?: boolean }) => string
  /** Null ends the preview. */
  peek: (peek: TabPeek | null) => void
  /** Width over height of the area a tab fills, undefined before layout. */
  stackAspect: () => number | undefined
}
export const TabStripContext = createContext<TabStripValue | null>(null)
