// The views open beside the tabs: floating over the app, docked as a tab of one tab's side panel, or docked in the left sidebar (one at a time).
// - Holds only which view is shown where; what it shows belongs to its kind (`defineSnapView`)
// - A view keeps its `id` while its path changes (a renamed file, a diagram moving to another system), so its content stays mounted
// - The array is the stacking order, the last one lies on top
// - Kept in `sessionStorage` like the open tabs: a reload brings them back, another browser tab has its own
import { onFileMove, onFileRemoval } from "@/lib/client"
import { isInside, sessionKey } from "@/lib/paths"
import { createStore } from "@/lib/store"

export interface SnapRect { x: number; y: number; width: number; height: number }

/** What a view shows; one kind shows the same `path` of the same project only once. */
export interface SnapParams {
  path: string
  projectSlug: string | null
  /** Name for a view whose path does not tell it, e.g. a plugin's title. */
  title?: string
}

export interface OpenView extends SnapParams {
  id: string
  /** The `kind` of its `defineSnapView`. */
  kind: string
  /** The floating window's place in client px; kept while docked, so floating again returns there. */
  rect: SnapRect
  /** Id of the tab whose side panel shows it or `SIDEBAR_DOCK`, null while it floats. */
  dockedIn: string | null
  /** Id of the tab that renders its content and shows it again once no frame does; the view lives as long as that tab. */
  owner?: string
  /** Counts how often it was docked: each time its tab comes to the front. */
  shown?: number
  /** Opened from an overview and not taken elsewhere since: the next thing opened there replaces it (`showBeside`). */
  isPreview?: boolean
}

/** `dockedIn` of the view in the left sidebar. */
export const SIDEBAR_DOCK = "sidebar"
/** `dockedIn` of a tab's own view that shows nowhere: closing it would lose what the tab holds in it, e.g. unsaved text. */
export const PUT_AWAY = "away"

const STORAGE_KEY = sessionKey("gigachad:snap-views")
const DEFAULT_SIZE = { width: 560, height: 420 }
export const MIN_VIEW_SIZE = { width: 320, height: 240 }
const EDGE_GAP_PX = 24
const TOP_BAR_PX = 64
/** Each further window opens this much lower and further left than the one before. */
const CASCADE_PX = 28
const CASCADE_STEPS = 6

export const openViews = createStore<readonly OpenView[]>([])

function update(next: readonly OpenView[]) {
  openViews.set(next)
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next))
  } catch {
    // Unavailable or full: the windows then last until the reload
  }
}

/** A new window's place: upper right, away from the sidebar and the text being read. */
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

/** Where the window of the view `id` opens: its last place, or a new one for a view that is not open. */
export function floatingRect(id: string | undefined): SnapRect {
  const views = openViews.get()
  return views.find((view) => view.id === id)?.rect ?? nextRect(views.filter((view) => view.dockedIn === null).length)
}

/** Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. Returns its id. */
export function openView(kind: string, params: SnapParams, rect?: SnapRect): string {
  const open = findView(kind, params)
  if (open) {
    floatView(open.id, rect)
    return open.id
  }
  const id = crypto.randomUUID()
  update([...openViews.get(), { ...params, id, kind, rect: rect ?? floatingRect(undefined), dockedIn: null }])
  return id
}

/** Id of the view of `kind` tab `owner` renders itself, open or not. */
export function ownedViewId(kind: string, owner: string): string {
  return `${kind}:${owner}`
}

/** Take the view tab `owner` renders itself out of it into a window on top. Returns its id. */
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
  raise(id, (view) => ({ ...view, rect: rect ?? view.rect, dockedIn: null, isPreview: undefined }))
  return id
}

/** Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before it floats again. */
export function dockView(id: string, dock: string) {
  const views = openViews.get()
  const view = views.find((open) => open.id === id)
  if (!view) return
  const others = views.filter((open) => open !== view).map((open) => dock === SIDEBAR_DOCK && open.dockedIn === dock ? { ...open, dockedIn: null } : open)
  update([...others, { ...view, dockedIn: dock, shown: (view.shown ?? 0) + 1 }])
}

/**
 * Show a view of `kind` in front in the side panel of tab `tabId`, or as a window for null. Returns its id.
 *
 * - One already open comes to the front, a window stays one
 * - Else it takes the place of the last preview of its kind there, so browsing leaves no pile of tabs
 */
export function showBeside(kind: string, params: SnapParams, tabId: string | null): string {
  const open = findView(kind, params)
  if (open?.dockedIn === null || (open && tabId === null)) placeView(open.id)
  else if (open && tabId !== null) dockView(open.id, tabId)
  if (open) return open.id
  const preview = openViews.get().find((view) => view.isPreview && view.kind === kind && view.dockedIn === tabId)
  if (preview && tabId !== null) {
    raise(preview.id, (view) => ({ ...view, title: undefined, ...params, shown: (view.shown ?? 0) + 1 }))
    return preview.id
  }
  const id = crypto.randomUUID()
  update([...openViews.get(), { ...params, id, kind, rect: floatingRect(undefined), dockedIn: tabId, shown: 1, isPreview: true }])
  return id
}

/** Put the window on top, optionally at a new place. */
export function placeView(id: string, rect?: SnapRect) {
  if (!rect && openViews.get().at(-1)?.id === id) return
  raise(id, (view) => rect ? { ...view, rect } : view)
}

/** What acts on a view that fills a tab: it is no open view, the tab holds it. */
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

/** Close the view's window or panel; what it shows stays. */
export function closeView(id: string) {
  const inTab = tabViews.get(id)
  if (inTab) return inTab.close()
  update(closing(openViews.get(), (view) => view.id === id))
}

/** Give the view back to the tab that owns it, which shows it in full again. */
export function returnView(id: string) {
  update(openViews.get().filter((view) => view.id !== id))
}

/** Give the view tab `owner` renders itself back to it when its window was closed; one still in a window or panel stays there. */
export function returnClosedView(owner: string) {
  const view = openViews.get().find((open) => open.owner === owner && open.dockedIn === PUT_AWAY)
  if (view) returnView(view.id)
}

/** Show the views docked in tab `tabId` as windows, for one that goes without the user closing it; its own view goes with it. */
export function floatViewsOfTab(tabId: string) {
  const views = openViews.get()
  if (views.some((view) => view.dockedIn === tabId || view.owner === tabId)) update(views.filter((view) => view.owner !== tabId).map((view) => view.dockedIn === tabId ? { ...view, dockedIn: null } : view))
}

/** Close the views docked in tab `tabId` and its own one, for a tab the user closes. */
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

/** The views in `raw`, none when it is absent or malformed. */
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
