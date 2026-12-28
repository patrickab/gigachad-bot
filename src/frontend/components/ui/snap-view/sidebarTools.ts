// The tools of the left sidebar: views with a button in its head (`sidebarTool` of their `defineSnapView`), e.g. memory or the zettelkasten.
// - A tool opens in the sidebar at once and can be taken out as a window; its button shows that it is open and closes it wherever it lies
// - One tool takes the place of another, which closes; any other view in the sidebar floats again (`dockView`)
// - A shortcut also opens a shut or covered sidebar for its tool, and closing the tool puts that back (`toggleToolByKey`)
// - Each tool is open once, and its `path` is the place within it, e.g. a note: it opens again where it was left
"use client"

import { useStore } from "@/hooks/useStore"
import { DEVICE_SETTINGS, readDeviceSetting, useDeviceSetting, writeDeviceSetting } from "@/lib/settings/deviceSettings"
import { sidebarTakeover, uncoverSidebar } from "../SidebarTakeover"
import { useIsContentShown } from "./content"
import { snapViewKind, type SnapViewKind } from "./defineSnapView"
import { closeView, dockView, navigateView, openView, openViews, placeView, SIDEBAR_DOCK, type OpenView, type SnapRect } from "./openViews"

const EDGE_GAP_PX = 32
const TOP_PX = 80

const lastPaths = new Map<string, string>()
/** Puts the sidebar back as it was before a shortcut opened it for the tool `kind`. Void once that tool is closed or taken out. */
let restoreSidebar: { kind: string; run: () => void } | null = null

/** Whether the open view is one of the sidebar's tools. */
export function isSidebarTool(view: OpenView): boolean {
  return snapViewKind(view.kind)?.sidebarTool !== undefined
}

/** Whether the view `id` lies in the left sidebar, where it is slim. */
export function useIsInSidebar(id: string): boolean {
  return useStore(openViews, (views) => views.some((view) => view.id === id && view.dockedIn === SIDEBAR_DOCK))
}

/** Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front, where it need not refresh. */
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

/** The tool's window before the user placed it: at the right, away from the sidebar. */
export function firstToolRect({ sidebarTool }: SnapViewKind): SnapRect | undefined {
  if (!sidebarTool) return undefined
  const width = Math.min(sidebarTool.windowSize.width, window.innerWidth - 2 * EDGE_GAP_PX)
  const height = Math.min(sidebarTool.windowSize.height, window.innerHeight - TOP_PX - EDGE_GAP_PX)
  return { x: window.innerWidth - width - EDGE_GAP_PX, y: TOP_PX, width, height }
}

function closeTool(view: OpenView) {
  lastPaths.set(view.kind, view.path)
  restoreSidebar = null
  closeView(view.id)
}

/** Show the open view in the left sidebar, in place of what it shows. */
export function dockInSidebar(id: string) {
  const shown = openViews.get().find((view) => view.dockedIn === SIDEBAR_DOCK && view.id !== id)
  if (shown && isSidebarTool(shown)) closeTool(shown)
  // Docked by hand, it was not a shortcut that opened the sidebar for it
  restoreSidebar = null
  dockView(id, SIDEBAR_DOCK)
}

/** Open the tool in the sidebar, or close it wherever it is open. */
export function toggleSidebarTool(tool: SnapViewKind) {
  const open = openViews.get().find((view) => view.kind === tool.kind)
  if (open) {
    const restore = open.dockedIn === SIDEBAR_DOCK && restoreSidebar?.kind === open.kind ? restoreSidebar : null
    closeTool(open)
    restore?.run()
  } else dockInSidebar(openView(tool.kind, { path: lastToolPath(tool), projectSlug: null }, firstToolRect(tool)))
}

/** Show the tool at `path`: where it is open already, else in the sidebar, which it opens. */
export function openSidebarTool(tool: SnapViewKind, path: string) {
  const open = openViews.get().find((view) => view.kind === tool.kind)
  if (open) navigateView(open.id, { path })
  const id = open?.id ?? openView(tool.kind, { path, projectSlug: null }, firstToolRect(tool))
  if (open?.dockedIn === null) return placeView(id)
  dockInSidebar(id)
  writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, false)
  uncoverSidebar()
}

/** What a tool's shortcut does: shows the tool, also in a shut or covered sidebar, or closes it when it is on screen. */
export function toggleToolByKey(tool: SnapViewKind) {
  const open = openViews.get().find((view) => view.kind === tool.kind)
  const claim = sidebarTakeover.get()
  const isCollapsed = readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)
  const isSidebarShown = claim ? claim.isOpen && !claim.isCovering : !isCollapsed
  if (open && (open.dockedIn !== SIDEBAR_DOCK || isSidebarShown)) return toggleSidebarTool(tool)
  openSidebarTool(tool, open?.path ?? lastToolPath(tool))
  if (isSidebarShown) return
  restoreSidebar = { kind: tool.kind, run: () => {
    writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, isCollapsed)
    const current = sidebarTakeover.get()
    if (claim && current?.host === claim.host) current.show({ isOpen: claim.isOpen, isCovering: claim.isCovering })
  } }
}
