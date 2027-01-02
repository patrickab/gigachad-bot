// Modes: a sidebar tool, e.g. the factory, with everything opened from it. Each tab has its own mode or none.
// - A mode is one thing: leaving it closes its list and its pages and puts the sidebar back as it was
// - The sidebar follows the tab in front: it shows that tab's mode where it was left
"use client"

import { useStore } from "@/hooks/useStore"
import { DEVICE_SETTINGS, readDeviceSetting, useDeviceSetting, writeDeviceSetting } from "@/lib/settings/deviceSettings"
import { readSessionState, writeSessionState } from "@/lib/storage"
import { createStore } from "@/lib/store"
import { sidebarTakeover, uncoverSidebar } from "../SidebarTakeover"
import { rightPanel, uncoverCenter } from "../center"
import { frontTab, stepOutOfTab, useIsContentShown } from "./content"
import { snapViewKind, type SnapViewKind } from "./defineSnapView"
import { closeModeViews, closeView, dockView, floatView, navigateView, openView, openViews, PUT_AWAY, showOwnBeside, SIDEBAR_DOCK, type OpenView } from "./openViews"

const SAVED_MODES = "gigachad:modes"
/** Closed tabs leave their mode behind, which must not pile up where it outlasts the app. */
const MAX_KEPT_MODES = 100
/** The tab of a mode opened before there is a tab. */
const NO_TAB = ""

interface Mode {
  kind: string
  path: string
  /** The view's `repo` when its tab was left, to come back with. While the tool is open, the view's own counts. */
  repo: string | null
  wasSidebarCollapsed: boolean
  /** Whether a view with a navigation of its own, e.g. the diff, filled the sidebar before. */
  wasTakenOver: boolean
}

const lastPaths = new Map<string, string>()
let lastRepo: string | null = null

type Modes = Readonly<Record<string, Mode>>

function storedModes(): Modes {
  try {
    return JSON.parse(readSessionState(SAVED_MODES) ?? "{}") as Modes
  } catch {
    return {}
  }
}

const modes = createStore<Modes>(typeof window === "undefined" ? {} : storedModes())

function setMode(tabId: string, mode: Mode | null) {
  const others = Object.fromEntries(Object.entries(modes.get()).filter(([id]) => id !== tabId).slice(1 - MAX_KEPT_MODES))
  modes.set(mode === null ? others : { ...others, [tabId]: mode })
  writeSessionState(SAVED_MODES, JSON.stringify(modes.get()))
}

const shownTabId = () => frontTab.get() ?? NO_TAB
const isCollapsed = () => readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)
const setCollapsed = (value: boolean) => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, value)

/** The tool docked in the sidebar, undefined without one. */
function dockedTool(): OpenView | undefined {
  return openViews.get().find((view) => view.dockedIn === SIDEBAR_DOCK && isSidebarTool(view))
}

/** The mode of tab `tabId` while its tool lies in the sidebar. */
function shownMode(tabId: string): Mode | null {
  const mode = modes.get()[tabId]
  return mode && dockedTool()?.kind === mode.kind ? mode : null
}

const dockedRepo = (views: readonly OpenView[], kind: string): string | null =>
  views.find((view) => view.dockedIn === SIDEBAR_DOCK && view.kind === kind)?.repo ?? null

/** `useModeRepo` outside of rendering. */
export const modeRepo = (kind: string): string | null => dockedRepo(openViews.get(), kind)

/** The checkout a mode was last opened for, null before the first. */
export const lastModeRepo = () => lastRepo

/** The checkout the tool `kind` in the sidebar was opened for, null when it follows the session in front. */
export function useModeRepo(kind: string): string | null {
  return useStore(openViews, (views) => dockedRepo(views, kind))
}

/** The mode in the sidebar, null without one. */
export function useShownModeKind(): string | null {
  return useStore(openViews, (views) => views.find((view) => view.dockedIn === SIDEBAR_DOCK && isSidebarTool(view))?.kind ?? null)
}

export function isSidebarTool(view: OpenView): boolean {
  return snapViewKind(view.kind)?.sidebarTool !== undefined
}

export function useIsInSidebar(id: string): boolean {
  return useStore(openViews, (views) => views.some((view) => view.id === id && view.dockedIn === SIDEBAR_DOCK))
}

/** Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front. */
export function useIsToolShown(id: string): boolean {
  const [isCollapsed] = useDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)
  const isInSidebar = useIsInSidebar(id)
  const isContentShown = useIsContentShown(id)
  return isContentShown && !(isInSidebar && isCollapsed)
}

/** Where the tool was left, "" at first. */
export function lastToolPath({ kind }: SnapViewKind): string {
  return lastPaths.get(kind) ?? ""
}

/** Close the tool and what was opened from it beside the tab in front. */
function closeTool(view: OpenView) {
  lastPaths.set(view.kind, view.path)
  closeModeViews(view.kind, shownTabId())
  setMode(shownTabId(), null)
  closeView(view.id)
}

/** Close a view that lost its place in the sidebar. What cannot be saved shows in a window instead, where its content says why; one the user brought back meanwhile stays where it is. */
async function closeDisplaced(view: OpenView, kind: SnapViewKind) {
  const saving = kind.save?.(view)
  if (!saving) return closeView(view.id)
  const isSaved = await saving
  const isStillAway = openViews.get().some(({ id, dockedIn }) => id === view.id && dockedIn === PUT_AWAY)
  if (!isStillAway) return
  if (isSaved) closeView(view.id)
  else floatView(view.id)
}

/** Show the open view in the left sidebar. A tool there closes; any other view is covered by a tool, and for another view it floats again, or closes once saved when its kind has a ledge. */
export function dockInSidebar(id: string) {
  const viewInPlace = () => openViews.get().find((view) => view.dockedIn === SIDEBAR_DOCK && view.id !== id)
  const shown = viewInPlace()
  if (shown && isSidebarTool(shown)) closeTool(shown)
  const isCovering = openViews.get().some((view) => view.id === id && isSidebarTool(view))
  // What the tool covered is back by now
  const displaced = viewInPlace()
  const displacedKind = displaced && snapViewKind(displaced.kind)
  if (isCovering || !displaced || !displacedKind?.hasLedge) return dockView(id, SIDEBAR_DOCK, { isCovering })
  // It waits out of sight for its save
  dockView(id, SIDEBAR_DOCK, { isCovering: true })
  void closeDisplaced(displaced, displacedKind)
}

/** `dockInSidebar`, with the sidebar open and nothing over it. */
export function showInSidebar(id: string) {
  dockInSidebar(id)
  setCollapsed(false)
  uncoverSidebar()
}

interface Entering {
  path?: string
  repo?: string | null
  /** Show the companion also when the tab is in the mode already and it was closed. */
  withCompanion?: boolean
}

/** What covers the tab's chat gives way to the entered mode, unless it was opened from it. */
function closeStageOfOtherMode(kind: string, tabId: string) {
  const stage = openViews.get().find((view) => view.isStage && view.dockedIn === tabId && view.mode !== kind)
  if (stage) closeView(stage.id)
}

/** Open the tool in the sidebar as the mode of the tab in front, in place of the mode before. */
export function enterMode(tool: SnapViewKind, { path = lastToolPath(tool), repo = null, withCompanion = false }: Entering = {}) {
  const tabId = shownTabId()
  const before = shownMode(tabId)
  const claim = sidebarTakeover.get()
  const wasSidebarCollapsed = before?.wasSidebarCollapsed ?? isCollapsed()
  const wasTakenOver = before?.wasTakenOver ?? Boolean(claim?.isOpen && claim.isCovering)
  const open = openViews.get().find((view) => view.kind === tool.kind)
  if (open) navigateView(open.id, { path, repo })
  dockInSidebar(open?.id ?? openView(tool.kind, { path, repo, projectSlug: null }))
  lastRepo = repo ?? lastRepo
  setMode(tabId, { kind: tool.kind, path, repo, wasSidebarCollapsed, wasTakenOver })
  setCollapsed(false)
  uncoverSidebar()
  closeStageOfOtherMode(tool.kind, tabId)
  if (withCompanion || before?.kind !== tool.kind) showCompanion(tool)
}

/** Show the mode's companion beside the tab in front, which has one of its own. */
function showCompanion(tool: SnapViewKind) {
  const tabId = shownTabId()
  const companion = tabId === NO_TAB ? null : tool.sidebarTool?.companion?.()
  if (companion) showOwnBeside(companion.kind, { path: "", projectSlug: null }, tabId)
}

export const isModeOpen = (): boolean => dockedTool() !== undefined

/** Close what was opened from the mode over its companion. Tells whether there was anything. */
export function closePagesOverCompanion(): boolean {
  const tool = dockedTool()
  const companion = tool && snapViewKind(tool.kind)?.sidebarTool?.companion?.()
  if (!companion) return false
  const views = openViews.get()
  const isCompanionShown = views.some((view) => view.kind === companion.kind && (view.dockedIn === null || view.dockedIn === shownTabId()))
  const pages = views.filter((view) => view.mode === tool.kind && view.dockedIn === shownTabId() && view.kind !== companion.kind)
  if (!isCompanionShown || pages.length === 0) return false
  for (const page of pages) closeView(page.id)
  return true
}

/** Close the mode of the tab in front with all it opened, and put the sidebar back. Tells whether there was one. */
export function leaveMode(): boolean {
  const tool = dockedTool()
  if (!tool) return false
  const mode = shownMode(shownTabId())
  closeTool(tool)
  if (mode) setCollapsed(mode.wasSidebarCollapsed)
  if (mode?.wasTakenOver) sidebarTakeover.get()?.show({ isOpen: true, isCovering: true })
  else if (!stepOutOfTab.get()) returnToDefaultView()
  return true
}

function closeStage(): boolean {
  const stage = openViews.get().find((view) => view.isStage && view.dockedIn === frontTab.get())
  if (stage) closeView(stage.id)
  return stage !== undefined
}

/** Close the pages the mode opened beside its stage: they came after it. Tells whether there was one. */
function closePagesBesideStage(): boolean {
  const tabId = frontTab.get()
  const views = openViews.get()
  const stage = views.find((view) => view.isStage && view.dockedIn === tabId)
  const pages = views.filter((view) => stage?.mode !== undefined && view.mode === stage.mode && !view.isStage && view.dockedIn === tabId)
  for (const page of pages) closeView(page.id)
  return pages.length > 0
}

/** Close what covers the whole tab in front. Tells whether there was anything. */
export const uncoverTab = (): boolean => uncoverCenter() || closeStage()

/** Close the innermost thing over the tab's chat: pages beside a stage, what covers the chat, the pages of its mode, then the mode. Tells whether there was one. */
export function stepOutOfMode(): boolean {
  return uncoverCenter() || closePagesBesideStage() || closeStage() || closePagesOverCompanion() || leaveMode()
}

/** After the last thing over the tab's chat closed: put the side panel away, its tabs stay. With a view left in the sidebar nothing happens. */
export function returnToDefaultView() {
  if (openViews.get().some((view) => view.dockedIn === SIDEBAR_DOCK)) return
  rightPanel.get()?.collapse()
}

/** Enter the mode, or leave it when it is on screen, with `isOfRepo` only for the same `repo`. Without a `repo` it opens only when it has something for the session in front. */
export function toggleMode(tool: SnapViewKind, { repo = null, isOfRepo = false }: { repo?: string | null; isOfRepo?: boolean } = {}) {
  const docked = dockedTool()
  const isShown = docked?.kind === tool.kind && isSidebarShown()
  const isRepoShown = !isOfRepo || (docked?.repo ?? null) === repo
  if (isShown && isRepoShown) leaveMode()
  else if (repo !== null || tool.sidebarTool?.isOfferedToSession?.() !== false) enterMode(tool, { repo })
}

function isSidebarShown(): boolean {
  const claim = sidebarTakeover.get()
  return claim ? claim.isOpen && !claim.isCovering : !isCollapsed()
}

/** Show the tool at `path` as the mode of the tab in front. */
export function openSidebarTool(tool: SnapViewKind, path: string) {
  const open = openViews.get().find((view) => view.kind === tool.kind)
  enterMode(tool, { path, repo: open?.repo ?? null })
}

let followedTab: string | null = null

/** Swap the sidebar's mode for the one of the tab that came to the front. Pages stay docked in their own tab. */
function followFrontTab() {
  const [left, entered] = [followedTab, frontTab.get()]
  if (entered === left || entered === null) return
  followedTab = entered
  if (left === null) {
    // A tool that was open before there was a tab belongs to the first one
    const tool = dockedTool()
    if (tool && !modes.get()[entered]) setMode(entered, { kind: tool.kind, path: tool.path, repo: tool.repo ?? null, wasSidebarCollapsed: isCollapsed(), wasTakenOver: false })
    return
  }
  const leaving = shownMode(left)
  const entering = modes.get()[entered]
  const tool = dockedTool()
  if (leaving && tool) setMode(left, { ...leaving, path: tool.path, repo: tool.repo ?? null })
  else setMode(left, null)
  if (!leaving && !entering) return
  const wasSidebarCollapsed = leaving?.wasSidebarCollapsed ?? isCollapsed()
  if (leaving && tool && tool.kind !== entering?.kind) closeView(tool.id)
  const kind = entering && snapViewKind(entering.kind)
  if (!kind) return setCollapsed(wasSidebarCollapsed)
  const open = openViews.get().find((view) => view.kind === kind.kind)
  if (open) navigateView(open.id, { path: entering.path, repo: entering.repo })
  dockView(open?.id ?? openView(kind.kind, { path: entering.path, repo: entering.repo, projectSlug: null }), SIDEBAR_DOCK, { isCovering: true })
  setMode(entered, { ...entering, wasSidebarCollapsed })
  setCollapsed(false)
}
frontTab.subscribe(followFrontTab)
