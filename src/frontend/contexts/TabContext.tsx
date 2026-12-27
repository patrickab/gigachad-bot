// A tab of the workspace and what it shows (`WorkspaceItem`), the item builders and readers, and the React contexts that hand
// the enclosing tab (or, in the app's chrome, the tab in front) to its components.
// - A tab never reads `ChromeTabContext`: sharing one context with the chrome would re-render every tab on a switch
// - A `pi` item names an agent thread (`piThreadOf`) or, legacy, a pre-thread Pi session (`pi.sessionId`, read only by the Pi
//   tab's `LegacySessionTab`, which imports it and rewrites the tab to its thread)
// - A tab showing its chat is in the chat's project (`chatProjectOf`), one showing an item is in the item's
// - Works with TabManager (navigation), tabWorkingDirectory and every surface that shows an item
"use client"

import { createContext, use, useCallback, useContext } from "react"
import type { TabConfig } from "@/contexts/SettingsContext"
import type { PiView } from "@/lib/domain/types"
import type { ThreadSummary } from "@/lib/domain/threads"
import { parseHistoryFile } from "@/lib/domain/historyFile"
import { opensInWorkbench } from "@/lib/domain/workbench"

/** Top-level workspace mode of a tab. */
export type AppSurface = "chat" | "canvas" | "document" | "pi" | "workbench" | "factory" | "plugin" | "view"

export interface WorkspaceItem {
  kind: "canvas" | "architecture" | "document" | "diff" | "changelog" | "pi" | "workbench" | "factory" | "plugin" | "view"
  /** A `diff` item holds the mounted directory it compares against HEAD, a `changelog` item the mounted directory whose merges it lists, a `pi` item its repo name, a `workbench` item its file, a `factory` item `<repo>` for its board or `<repo>/<task id>`, a `plugin` item its plugin's name in `projectSlug`, a `view` item the path of its `view`. */
  path: string
  projectSlug: string | null
  /** The path a `workbench` item was opened under, kept when the file is renamed so its editor session goes on. */
  sessionKey?: string
  /** The LaTeX project folder a `workbench` item shows: opening another file of it switches this tab's buffer. */
  texFolder?: string
  /** The Pi `document` chat session a `workbench` item or a notebook `document` item shows. */
  chat?: { sessionId: string }
  /** The agent thread a `workbench` item was opened from: the document's chat until the item shows another. */
  fromThread?: string
  /** What a `pi` item shows: its repo and thread (or a legacy Pi session). */
  pi?: PiView
  /** The title of a `plugin` item's plugin when it was opened. */
  pluginTitle?: string
  /** The kind (`defineSnapView`) a `view` item shows: any view without a surface of its own, e.g. a note or a finding. */
  view?: string
  /** The `path` of a `view` item is a file's, which the tab follows when it is moved or deleted. */
  isFileView?: boolean
  /** The name a `view` item was opened with. */
  viewTitle?: string
  /** The name the view gives itself once it was shown, for the lists of tabs. */
  viewName?: string
}

/** Surface that shows each kind of item. */
const SURFACE_OF: Record<WorkspaceItem["kind"], AppSurface> = {
  canvas: "canvas",
  architecture: "canvas",
  document: "document",
  diff: "document",
  changelog: "document",
  pi: "pi",
  workbench: "workbench",
  factory: "factory",
  plugin: "plugin",
  view: "view",
}

/** A Pi tab item of `pi` in `repo`, named by the repo's last path segment. */
function piItem(repo: string, threadId: string | null, projectSlug: string | null): WorkspaceItem {
  return { kind: "pi", path: repo.split("/").pop() || repo, projectSlug, pi: { threadId, repo } }
}

/** A new agent thread in `directory`: any folder, its absolute path is the tab's `repo`. */
export function newPiItem(directory: string, projectSlug: string | null): WorkspaceItem {
  const repo = directory.replace(/\/+$/, "") || "/"
  return piItem(repo, null, projectSlug)
}

/** The Pi tab item that shows the existing thread `summary`, in its folder. */
export function threadItem(summary: Pick<ThreadSummary, "cwd" | "threadId">, projectSlug: string | null): WorkspaceItem {
  return piItem(summary.cwd, summary.threadId, projectSlug)
}

/** The item that shows the file `path`: in the workbench when it is available and the file is one of its kinds, else in the document editor. */
export function fileItem(path: string, projectSlug: string | null, workbench: boolean): WorkspaceItem {
  return { kind: workbench && opensInWorkbench(path) ? "workbench" : "document", path, projectSlug }
}

export interface Tab {
  id: string
  chatId: string
  historyFile: string | null
  title: string | null
  config: TabConfig
  projectSlug: string | null
  /** The project of the unsaved chat, kept while an item moves `projectSlug`: read it through `chatProjectOf`. */
  chatProjectSlug: string | null
  workspaceItem: WorkspaceItem | null
  /** The chat covers the held item. */
  itemHidden: boolean
  /** Id of the tab this one was opened over: closing it goes back there. */
  openedFrom?: string
}

/** The item the tab shows; null when it shows its chat (no item, or the item is hidden behind the chat). */
export function shownItem(tab: Tab): WorkspaceItem | null {
  return tab.itemHidden ? null : tab.workspaceItem
}

/** The surface the tab shows: its shown item's, else "chat". */
export function tabSurface(tab: Tab): AppSurface {
  const item = shownItem(tab)
  return item ? SURFACE_OF[item.kind] : "chat"
}

/** The tab's shown item when it is of `kind`, else null. */
export function itemOf<K extends WorkspaceItem["kind"]>(tab: Tab, kind: K): (WorkspaceItem & { kind: K }) | null {
  const item = shownItem(tab)
  return item?.kind === kind ? item as WorkspaceItem & { kind: K } : null
}

/** The agent thread the tab shows, null on any other surface or before its first message. */
export function piThreadOf(tab: Tab): string | null {
  return itemOf(tab, "pi")?.pi?.threadId ?? null
}

/** Tab fields that show `item` on its surface, in its project. */
export function showingItem(item: WorkspaceItem): Pick<Tab, "workspaceItem" | "projectSlug" | "itemHidden"> {
  return { workspaceItem: item, projectSlug: item.projectSlug, itemHidden: false }
}

/** The project of the tab's chat: a saved chat's is the one its file is in. */
export function chatProjectOf(tab: Tab): string | null {
  return tab.historyFile ? parseHistoryFile(tab.historyFile).slug : tab.chatProjectSlug
}

/** Actions bound to one tab; each is stable for the tab's lifetime. */
export interface TabActions {
  /** Describe tab activity and optionally show a loading spinner in the workspace switcher. */
  setModeLabel: (label: string, loading?: boolean) => void
  updateConfig: (config: Partial<TabConfig>) => void
  setWorkspaceItem: (item: WorkspaceItem) => void
  /** Cover the held item with the chat. */
  hideItem: () => void
  /** Let go of the held item, the chat shows. */
  dropItem: () => void
  setHistoryFile: (historyFile: string | null) => void
  setTitle: (title: string | null) => void
}

export interface TabContextValue extends TabActions {
  tab: Tab
  /** Tabs stay mounted in the background, so key listeners must check this to fire for the frontmost tab only. */
  isActive: boolean
}

export const TabContext = createContext<TabContextValue | null>(null)

/** The tab in front, for the app's chrome around the tabs. */
// Its own context: React schedules every consumer under an outer provider of the same context, so one shared with the tabs would re-render every tab on a switch
export const ChromeTabContext = createContext<TabContextValue | null>(null)

/** The enclosing tab, else in the app's chrome the tab in front: a tab never reads the chrome's context, so it never subscribes to it. */
export function useTabValue(): TabContextValue | null {
  return useContext(TabContext) ?? use(ChromeTabContext)
}

/** The enclosing tab; in the app's chrome the tab in front. Throws outside a `TabManager`. */
export function useTab(): TabContextValue {
  const value = useTabValue()
  if (!value) throw new Error("useTab must be used inside a tab")
  return value
}

/** Whether the enclosing tab is frontmost; true outside a tab. */
export function useTabActive(): boolean {
  return useTabValue()?.isActive ?? true
}

/** Whether a view's content, which lies outside every tab, can be seen (`SnapContentLayer`); true for everything else. */
export const ContentShownContext = createContext(true)

/** Whether what the caller reads can be seen: its tab is in front, or the view it lies in shows. */
export function useIsInFront(): boolean {
  const isContentShown = useContext(ContentShownContext)
  return useTabActive() && isContentShown
}

/** Id of the enclosing tab, for the app's chrome the tab in front, null outside both. */
export function useTabId(): string | null {
  return useTabValue()?.tab.id ?? null
}

/** Brings tab `id` to the front. Null outside a `TabManager`. */
export const ShowTabContext = createContext<((id: string) => void) | null>(null)

/** Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`. */
export const TabActivityContext = createContext<((id: string) => void) | null>(null)

/**
 * Marks the enclosing tab as worked in, for the tab picker's order.
 *
 * - Chats and agents: a message sent or a model turn ended
 * - Canvas: a keystroke; documents, notebooks and workbenches: an edit or an agent turn
 */
export function useMarkTabActivity(): () => void {
  const mark = useContext(TabActivityContext)
  const id = useTabId()
  return useCallback(() => { if (mark && id) mark(id) }, [mark, id])
}

/** Id of the tab the tab picker previews, null while it previews none. */
export const TabPeekContext = createContext<string | null>(null)

/** Whether the enclosing tab is on screen: in front or previewed by the tab picker; true outside a tab. */
export function useTabShown(): boolean {
  const value = useTabValue()
  const peekedTabId = useContext(TabPeekContext)
  return !value || value.isActive || value.tab.id === peekedTabId
}
