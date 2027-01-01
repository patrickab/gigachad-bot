// A tab of the workspace, what it shows, and the contexts that hand components the tab around them, in the app's chrome the tab in front.
"use client"

import { createContext, use, useCallback, useContext, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import type { TabConfig } from "@/contexts/SettingsContext"
import type { PiView } from "@/lib/domain/types"
import type { ThreadSummary } from "@/lib/domain/threads"
import { parseHistoryFile } from "@/lib/domain/historyFile"
import { opensInWorkbench, WORKBENCH_KINDS, type WorkbenchKind } from "@/lib/domain/workbench"

export type AppSurface = "chat" | "canvas" | "document" | "pi" | "workbench" | "factory" | "plugin" | "view"

export interface WorkspaceItem {
  kind: "canvas" | "architecture" | "document" | "diff" | "changelog" | "pi" | "workbench" | "factory" | "plugin" | "view"
  /**
   * - `diff`, `changelog`: a mounted directory
   * - `pi`: the repo's name
   * - `factory`: `<repo>` for its board, or `<repo>/<task id>`
   * - `view`: the path of its `view`
   * - other kinds: their file
   */
  path: string
  /** A `plugin` item holds its plugin's name here. */
  projectSlug: string | null
  /** The path a `workbench` item or a notebook `document` item was opened under, kept when the file is renamed so its editor session goes on. */
  sessionKey?: string
  /** The LaTeX project folder a `workbench` item shows: opening another file of it switches this tab's buffer. */
  texFolder?: string
  /** The Pi `document` chat session a `workbench` item or a notebook `document` item shows. */
  chat?: { sessionId: string }
  /** The agent thread a `workbench` item was opened from: the document's chat until the item shows another. */
  fromThread?: string
  /** A `pi` item's repo and thread, or a Pi session stored before threads. */
  pi?: PiView
  /** The title of a `plugin` item's plugin when it was opened. */
  pluginTitle?: string
  /** The kind (`defineSnapView`) a `view` item shows: any view without a surface of its own, e.g. a note or a finding. */
  view?: string
  /** The `path` of a `view` item is a file's, which the tab follows when it is moved or deleted. */
  isFileView?: boolean
  /** The name a `view` item was opened with. */
  viewTitle?: string
  /** The checkout a `view` item's tool was opened for, null or absent to follow the session in front. */
  viewRepo?: string | null
  /** The name the view gives itself once it was shown, for the lists of tabs. */
  viewName?: string
}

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

function piItem(repo: string, threadId: string | null, projectSlug: string | null): WorkspaceItem {
  return { kind: "pi", path: repo.split("/").pop() || repo, projectSlug, pi: { threadId, repo } }
}

export function newPiItem(directory: string, projectSlug: string | null): WorkspaceItem {
  const repo = directory.replace(/\/+$/, "") || "/"
  return piItem(repo, null, projectSlug)
}

export function threadItem(summary: Pick<ThreadSummary, "cwd" | "threadId">, projectSlug: string | null): WorkspaceItem {
  return piItem(summary.cwd, summary.threadId, projectSlug)
}

/** `workbenches` are the kinds that can open here. */
export function fileItem(path: string, projectSlug: string | null, workbenches: readonly WorkbenchKind[] = WORKBENCH_KINDS): WorkspaceItem {
  return { kind: opensInWorkbench(path, workbenches) ? "workbench" : "document", path, projectSlug }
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

export function tabSurface(tab: Tab): AppSurface {
  const item = shownItem(tab)
  return item ? SURFACE_OF[item.kind] : "chat"
}

export function itemOf<K extends WorkspaceItem["kind"]>(tab: Tab, kind: K): (WorkspaceItem & { kind: K }) | null {
  const item = shownItem(tab)
  return item?.kind === kind ? item as WorkspaceItem & { kind: K } : null
}

/** The agent thread the tab shows, null on any other surface or before its first message. */
export function piThreadOf(tab: Tab): string | null {
  return itemOf(tab, "pi")?.pi?.threadId ?? null
}

export function showingItem(item: WorkspaceItem): Pick<Tab, "workspaceItem" | "projectSlug" | "itemHidden"> {
  return { workspaceItem: item, projectSlug: item.projectSlug, itemHidden: false }
}

/** The project of the tab's chat: a saved chat's is the one its file is in. */
export function chatProjectOf(tab: Tab): string | null {
  return tab.historyFile ? parseHistoryFile(tab.historyFile).slug : tab.chatProjectSlug
}

/** Actions bound to one tab; each is stable for the tab's lifetime. */
export interface TabActions {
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
  /** False while the tab is mounted in the background: key listeners check it. */
  isActive: boolean
}

export const TabContext = createContext<TabContextValue | null>(null)

/** The tab in front, for the app's chrome around the tabs. */
// Separate from `TabContext`: React schedules every consumer under an outer provider of the same context, so sharing one would re-render every tab on a switch
export const ChromeTabContext = createContext<TabContextValue | null>(null)

/** A tab without the one thing a switch of tabs changes: reading it renders nothing when its tab comes to the front or leaves it. */
export interface SteadyTab extends TabActions {
  tab: Tab
  /** Whether the tab is frontmost at the time of the call, for event handlers. */
  readIsActive: () => boolean
}

const SteadyTabContext = createContext<SteadyTab | null>(null)

/** Puts `children` into `tab`. `actions` must be stable. */
export function TabProvider({ tab, isActive, actions, children }: { tab: Tab; isActive: boolean; actions: TabActions; children: ReactNode }) {
  const isActiveRef = useRef(isActive)
  useLayoutEffect(() => { isActiveRef.current = isActive }, [isActive])
  const [readIsActive] = useState(() => () => isActiveRef.current)
  const value = useMemo<TabContextValue>(() => ({ tab, isActive, ...actions }), [tab, isActive, actions])
  const steady = useMemo<SteadyTab>(() => ({ tab, readIsActive, ...actions }), [tab, readIsActive, actions])
  return <TabContext.Provider value={value}><SteadyTabContext.Provider value={steady}>{children}</SteadyTabContext.Provider></TabContext.Provider>
}

/** Like `useTabValue`, for a reader that does not show whether the tab is in front. */
export function useSteadyTab(): SteadyTab | null {
  const steady = useContext(SteadyTabContext)
  if (steady) return steady
  // The app's chrome shows whichever tab is in front, so there a switch changes the tab itself
  const value = use(TabContext) ?? use(ChromeTabContext)
  return value && { ...value, readIsActive: () => value.isActive }
}

const isAlwaysActive = () => true

/** Tells whether the enclosing tab is frontmost, at the time of the call; true outside a tab. For handlers: it renders nothing on a switch. */
export function useReadTabActive(): () => boolean {
  return useSteadyTab()?.readIsActive ?? isAlwaysActive
}

/** The enclosing tab, in the app's chrome the tab in front, null outside both. */
export function useTabValue(): TabContextValue | null {
  // `use` runs only outside a tab, so a tab never subscribes to the chrome's context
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

/** Whether a view's content, which lies outside every tab, can be seen; true for everything else. */
export const ContentShownContext = createContext(true)

/** Whether what the caller reads can be seen: its tab is in front, or the view it lies in shows. */
export function useIsInFront(): boolean {
  const isContentShown = useContext(ContentShownContext)
  return useTabActive() && isContentShown
}

/** Id of the enclosing tab, in the app's chrome of the tab in front, null outside both. */
export function useTabId(): string | null {
  return useSteadyTab()?.tab.id ?? null
}

/** Id of the enclosing tab, null everywhere else, the app's chrome included. */
export function useEnclosingTabId(): string | null {
  return (useContext(SteadyTabContext) ?? use(TabContext))?.tab.id ?? null
}

/** Brings tab `id` to the front. Null outside a `TabManager`. */
export const ShowTabContext = createContext<((id: string) => void) | null>(null)

/** Close a tab. Stable, unlike the tab strip's value: reading it renders nothing when the tabs change. */
export const CloseTabContext = createContext<((id: string) => void) | null>(null)

/** Records that the user worked in tab `id` now: what orders the tab picker. Null outside a `TabManager`. */
export const TabActivityContext = createContext<((id: string) => void) | null>(null)

/** Marks the enclosing tab as worked in, for the tab picker's order. */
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
