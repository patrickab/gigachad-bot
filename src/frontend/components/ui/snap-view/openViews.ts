// Which views are open beside the tabs and where: floating over the app, docked in a tab's side panel, or docked in the left sidebar (one at a time).
// A reload brings them back; another browser tab has its own.
import { onFileMove, onFileRemoval } from "@/lib/client"
import { isInside, sessionKey } from "@/lib/paths"
import { createStore } from "@/lib/store"

export interface SnapRect { x: number; y: number; width: number; height: number }

/** What a view shows; one kind shows the same `path` of the same project only once. */
export interface SnapParams {
  path: string
  projectSlug: string | null
  /** For a view whose path does not name it, e.g. a plugin's title. */
  title?: string
  /** Checkout of the project a sidebar's tool was opened for, also as a window or in a tab; null or absent to follow the session in front. */
  repo?: string | null
}

export interface OpenView extends SnapParams {
  /** Stays the same while what the view shows changes. */
  id: string
  kind: string
  /** The floating window's place in client px, also its last one while docked. */
  rect: SnapRect
  /** Id of the tab whose side panel shows it, `SIDEBAR_DOCK` or `PUT_AWAY`; null while it floats. */
  dockedIn: string | null
  /** Id of the tab that renders its content itself; the view lives as long as that tab. */
  owner?: string
  /** How often it was docked: each time it comes to the front of its side panel. */
  shown?: number
  /** Opened from an overview and not taken elsewhere since: the next thing opened there replaces it. */
  isPreview?: boolean
  /** Kind of the sidebar's view it was opened from: it closes together with that mode. */
  mode?: string
  /** Fills the middle of the tab `dockedIn` instead of its side panel. */
  isStage?: boolean
}

/** `dockedIn` of the view in the left sidebar. */
export const SIDEBAR_DOCK = "sidebar"
/** `dockedIn` of a view that shows nowhere but keeps e.g. unsaved text: a closed one that its tab renders, or one a tool covers in the left sidebar. */
export const PUT_AWAY = "away"

const STORAGE_KEY = sessionKey("gigachad:snap-views")
const DEFAULT_SIZE = { width: 560, height: 420 }
export const MIN_VIEW_SIZE = { width: 320, height: 240 }
const EDGE_GAP_PX = 24
const TOP_BAR_PX = 64
/** Each further window opens this much lower and further left than the one before. */
const CASCADE_PX = 28
const CASCADE_STEPS = 6

/** In stacking order, the last one on top. */
export const openViews = createStore<readonly OpenView[]>([])

/** Whether a tool took the view's place in the left sidebar. */
export function isCoveredInSidebar(view: OpenView): boolean {
  return view.dockedIn === PUT_AWAY && !view.owner
}

/** `views` with the covered one back in the left sidebar once that is free. */
function uncovered(views: readonly OpenView[]): readonly OpenView[] {
  if (views.some((view) => view.dockedIn === SIDEBAR_DOCK)) return views
  return views.map((view) => isCoveredInSidebar(view) ? { ...view, dockedIn: SIDEBAR_DOCK } : view)
}

/** Stages that were closed and still slide away, whose content stays until then. */
export const leavingStages = createStore<readonly OpenView[]>([])
/** Ids of the tabs that show a closed stage on its way. */
const tabsHoldingStages = new Set<string>()

/** Forget the closed stage of tab `tabId`, which slid away. */
export function endLeavingStage(tabId: string) {
  if (leavingStages.get().some((view) => view.dockedIn === tabId)) leavingStages.set(leavingStages.get().filter((view) => view.dockedIn !== tabId))
}

/** Keep closed stages of tab `tabId` until `endLeavingStage`, for as long as the returned function did not run. */
export function holdLeavingStages(tabId: string): () => void {
  tabsHoldingStages.add(tabId)
  return () => {
    tabsHoldingStages.delete(tabId)
    endLeavingStage(tabId)
  }
}

/** Keep the stages that close with `next`. One that shows elsewhere or makes room for another stage is no longer needed. */
function keepClosedStages(next: readonly OpenView[]) {
  const isHeld = (view: OpenView) => view.isStage === true && view.dockedIn !== null && tabsHoldingStages.has(view.dockedIn)
  const isStillNeeded = (stage: OpenView) => !next.some((view) => view.id === stage.id || (view.isStage && view.dockedIn === stage.dockedIn))
  const before = leavingStages.get()
  const closed = openViews.get().filter(isHeld)
  if (before.length > 0 || closed.length > 0) leavingStages.set([...before, ...closed].filter(isStillNeeded))
}

function update(views: readonly OpenView[]) {
  const next = uncovered(views)
  keepClosedStages(next)
  openViews.set(next)
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next))
  } catch {
    // Unavailable or full: the views then last until the reload
  }
}

function nextRect(openCount: number): SnapRect {
  const width = Math.max(MIN_VIEW_SIZE.width, Math.min(DEFAULT_SIZE.width, window.innerWidth - 2 * EDGE_GAP_PX))
  const height = Math.max(MIN_VIEW_SIZE.height, Math.min(DEFAULT_SIZE.height, window.innerHeight - TOP_BAR_PX - 2 * EDGE_GAP_PX))
  const shift = (openCount % CASCADE_STEPS) * CASCADE_PX
  return { x: Math.max(EDGE_GAP_PX, window.innerWidth - width - 4 * EDGE_GAP_PX - shift), y: TOP_BAR_PX + EDGE_GAP_PX + shift, width, height }
}

/** The open view of `kind` that shows `params`. */
export function findView(kind: string, { path, projectSlug }: SnapParams): OpenView | undefined {
  return openViews.get().find((view) => !view.owner && view.kind === kind && view.path === path && view.projectSlug === projectSlug)
}

/** The open view of `kind` with `params` that tab `tabId` may show: what a mode opened beside or over another tab stays there. */
function findViewForTab(kind: string, { path, projectSlug }: SnapParams, tabId: string): OpenView | undefined {
  const isOfOtherTab = (view: OpenView) => (view.isStage === true || view.mode !== undefined) && ![null, tabId, SIDEBAR_DOCK, PUT_AWAY].includes(view.dockedIn)
  return openViews.get().find((view) => !view.owner && view.kind === kind && view.path === path && view.projectSlug === projectSlug && !isOfOtherTab(view))
}

/** Where the window of the view `id` opens: its last place, or a new one for a view that is not open. */
export function floatingRect(id: string | undefined): SnapRect {
  const views = openViews.get()
  return views.find((view) => view.id === id)?.rect ?? nextRect(views.filter((view) => view.dockedIn === null).length)
}

/** Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. An open one takes over the `repo` given. Returns its id. */
export function openView(kind: string, params: SnapParams, rect?: SnapRect): string {
  const open = findView(kind, params)
  if (open) {
    if (params.repo !== undefined) navigateView(open.id, { repo: params.repo })
    floatView(open.id, rect)
    return open.id
  }
  const id = crypto.randomUUID()
  update([...openViews.get(), { ...params, id, kind, rect: rect ?? floatingRect(undefined), dockedIn: null }])
  return id
}

/** Id of the view of `kind` that tab `owner` renders itself, open or not. */
export function ownedViewId(kind: string, owner: string): string {
  return `${kind}:${owner}`
}

/** Show the view that tab `owner` renders itself as a window on top. Returns its id. */
export function floatOwnView(kind: string, owner: string, params: SnapParams, rect?: SnapRect): string {
  const id = ownedViewId(kind, owner)
  if (!openViews.get().some((view) => view.id === id)) {
    update([...openViews.get(), { ...params, id, kind, owner, rect: rect ?? floatingRect(undefined), dockedIn: null }])
  } else floatView(id, rect)
  return id
}

/** Replace the view `id` by `change` of it and put it on top. */
function raise(id: string, change: (view: OpenView) => OpenView) {
  const views = openViews.get()
  const view = views.find((open) => open.id === id)
  if (view) update([...views.filter((open) => open !== view), change(view)])
}

/** Show the open view as a window on top, at `rect` or its last place. Returns its id. */
export function floatView(id: string, rect?: SnapRect): string {
  raise(id, (view) => ({ ...view, rect: rect ?? view.rect, dockedIn: null, isPreview: undefined, mode: undefined, isStage: undefined }))
  return id
}

/** Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before it floats again or, with `isCovering`, returns once this one leaves. */
export function dockView(id: string, dock: string, { isCovering = false } = {}) {
  const views = openViews.get()
  const view = views.find((open) => open.id === id)
  if (!view) return
  const others = views.filter((open) => open !== view).map((open) => dock === SIDEBAR_DOCK && open.dockedIn === dock ? { ...open, dockedIn: isCovering && !open.owner ? PUT_AWAY : null } : open)
  update([...others, { ...view, dockedIn: dock, isStage: undefined, shown: (view.shown ?? 0) + 1 }])
}

/**
 * Show a view of `kind` in front in the side panel of tab `tabId`, or as a window for null. Returns its id.
 * An open window stays one; a newly opened view replaces the last preview of its kind there.
 */
export function showBeside(kind: string, params: SnapParams, tabId: string | null): string {
  const open = tabId === null ? findView(kind, params) : findViewForTab(kind, params, tabId)
  if (open?.dockedIn === null || (open && tabId === null)) placeView(open.id)
  else if (open && tabId !== null) dockView(open.id, tabId)
  if (open) return open.id
  const preview = openViews.get().find((view) => view.isPreview && !view.isStage && view.kind === kind && view.dockedIn === tabId)
  if (preview && tabId !== null) {
    raise(preview.id, (view) => ({ ...view, title: undefined, ...params, shown: (view.shown ?? 0) + 1 }))
    return preview.id
  }
  const id = crypto.randomUUID()
  update([...openViews.get(), { ...params, id, kind, rect: floatingRect(undefined), dockedIn: tabId, shown: 1, isPreview: true, mode: sidebarKind() }])
  return id
}

/** Show the view of `kind` that tab `tabId` has for itself in front in its side panel; other tabs keep theirs. An open window stays one. */
export function showOwnBeside(kind: string, params: SnapParams, tabId: string) {
  const candidates = openViews.get().filter((view) => view.kind === kind && !view.isStage)
  const window = candidates.find((view) => view.dockedIn === null)
  if (window) return placeView(window.id)
  const own = candidates.find((view) => view.dockedIn === tabId)
  if (own) return raise(own.id, (view) => ({ ...view, ...params, mode: sidebarKind(), shown: (view.shown ?? 0) + 1 }))
  update([...openViews.get(), { ...params, id: crypto.randomUUID(), kind, rect: floatingRect(undefined), dockedIn: tabId, shown: 1, mode: sidebarKind() }])
}

/** Kind of the view docked in the left sidebar, undefined without one. */
function sidebarKind(): string | undefined {
  return openViews.get().find((view) => view.dockedIn === SIDEBAR_DOCK)?.kind
}

/** Fill the middle of tab `tabId` with a view of `kind`, in place of the one there before. Returns its id. */
export function showOnStage(kind: string, params: SnapParams, tabId: string): string {
  // One opened again while it slides away goes on where it was
  const isLeaving = (view: OpenView) => view.dockedIn === tabId && view.kind === kind && view.path === params.path && view.projectSlug === params.projectSlug
  const id = (findViewForTab(kind, params, tabId) ?? leavingStages.get().find(isLeaving))?.id ?? crypto.randomUUID()
  const others = openViews.get().filter((view) => view.id !== id && !(view.isStage && view.dockedIn === tabId))
  update([...others, { ...params, id, kind, rect: floatingRect(id), dockedIn: tabId, isStage: true, mode: sidebarKind() }])
  return id
}

/** Close what was opened from the mode `kind` in tab `tabId`, in one step. */
export function closeModeViews(kind: string, tabId: string) {
  update(closing(openViews.get(), (view) => view.mode === kind && view.dockedIn === tabId))
}

/** Put the window on top, optionally at a new place. */
export function placeView(id: string, rect?: SnapRect) {
  if (!rect && openViews.get().at(-1)?.id === id) return
  raise(id, (view) => rect ? { ...view, rect } : view)
}

interface TabViewActions { navigate: (params: Partial<SnapParams>) => void; close: () => void }
const tabViews = new Map<string, TabViewActions>()

/** Id of the view that fills tab `tabId`. */
export function tabViewId(tabId: string): string {
  return `tab:${tabId}`
}

/** Let `navigateView` and `closeView` reach the view that fills a tab until the returned function runs. */
export function holdTabView(id: string, actions: TabViewActions): () => void {
  tabViews.set(id, actions)
  return () => { if (tabViews.get(id) === actions) tabViews.delete(id) }
}

/** Point the view at something else of its kind; its content stays mounted. */
export function navigateView(id: string, params: Partial<SnapParams>) {
  const inTab = tabViews.get(id)
  if (inTab) return inTab.navigate(params)
  update(openViews.get().map((view) => view.id === id ? { ...view, ...params } : view))
}

/** `views` without the ones `isClosed` picks; a tab's own view is only put away. */
function closing(views: readonly OpenView[], isClosed: (view: OpenView) => boolean): OpenView[] {
  return views.filter((view) => view.owner || !isClosed(view)).map((view) => isClosed(view) ? { ...view, dockedIn: PUT_AWAY } : view)
}

/** Close the view wherever it shows; one that its tab renders is only put away. */
export function closeView(id: string) {
  const inTab = tabViews.get(id)
  if (inTab) return inTab.close()
  update(closing(openViews.get(), (view) => view.id === id))
}

/** Give the view back to the tab that owns it, which shows it in full again. */
export function returnView(id: string) {
  update(openViews.get().filter((view) => view.id !== id))
}

/** Give tab `owner` its own view back when that was closed; one still in a window or panel stays there. */
export function returnClosedView(owner: string) {
  const view = openViews.get().find((open) => open.owner === owner && open.dockedIn === PUT_AWAY)
  if (view) returnView(view.id)
}

/** For a tab that goes without the user closing it: the views docked in it become windows, its own one goes with it. */
export function floatViewsOfTab(tabId: string) {
  const views = openViews.get()
  if (views.some((view) => view.dockedIn === tabId || view.owner === tabId)) update(views.filter((view) => view.owner !== tabId).map((view) => view.dockedIn === tabId ? { ...view, dockedIn: null } : view))
}

/** For a tab the user closes: closes the views docked in it and its own one. */
export function closeViewsOfTab(tabId: string) {
  const views = openViews.get()
  if (views.some((view) => view.dockedIn === tabId || view.owner === tabId)) update(closing(views.filter((view) => view.owner !== tabId), (view) => view.dockedIn === tabId))
}

/** Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path. */
export function relocateViewProject(oldSlug: string, newSlug: string) {
  const views = openViews.get()
  if (!views.some((view) => view.projectSlug === oldSlug)) return
  update(views.map((view) => view.projectSlug !== oldSlug ? view : {
    ...view, projectSlug: newSlug, path: view.path.replace(/^(project|graph)\/([^/]+)(?=\/)/, (prefix, root: string, slug: string) => slug === oldSlug ? `${root}/${newSlug}` : prefix),
  }))
}

/** The well-formed views in `raw`. */
function parseOpenViews(raw: string | null): OpenView[] {
  try {
    const saved: unknown = JSON.parse(raw ?? "[]")
    return Array.isArray(saved) ? (saved as OpenView[]).filter((view) => typeof view?.id === "string" && typeof view.kind === "string" && typeof view.path === "string" && typeof view.rect?.width === "number") : []
  } catch {
    return []
  }
}

/**
 * Bring back the views open before a reload and follow renamed and deleted files until the returned function runs.
 *
 * - `projectOf` names the project of a file after its move
 * - `showsFile` tells whether a view's path is a file's, unlike e.g. a plugin's name
 */
export function watchOpenViews({ projectOf, showsFile }: { projectOf: (path: string, current: string | null) => string | null; showsFile: (view: OpenView) => boolean }): () => void {
  try {
    const saved = parseOpenViews(sessionStorage.getItem(STORAGE_KEY))
    if (saved.length > 0 && openViews.get().length === 0) openViews.set(saved)
  } catch {
    // Unavailable: start without windows
  }
  const stopMoves = onFileMove(({ from, to }) => {
    const views = openViews.get()
    const isMoved = (view: OpenView) => view.path === from && showsFile(view)
    if (views.some(isMoved)) update(views.map((view) => isMoved(view) ? { ...view, path: to, projectSlug: projectOf(to, view.projectSlug) } : view))
  })
  const stopRemovals = onFileRemoval((removed) => {
    const views = openViews.get()
    const isGone = (view: OpenView) => showsFile(view) && isInside(view.path, removed)
    if (views.some(isGone)) update(views.filter((view) => !isGone(view)))
  })
  return () => { stopMoves(); stopRemovals() }
}
