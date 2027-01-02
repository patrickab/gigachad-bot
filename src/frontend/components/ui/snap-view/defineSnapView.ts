// The kinds of views that float and snap: a feature describes its view once with `defineSnapView` and opens it with `openSnapView`.
// The app imports every definition at its start, or a reload cannot restore open views of that kind.
import type { ReactNode } from "react"
import type { LucideIcon } from "lucide-react"
import type { WorkspaceItem } from "@/contexts/TabContext"
import { closeView, openView, openViews, type OpenView, type SnapParams, type SnapRect } from "./openViews"

export interface SnapViewKind {
  /** Unique and stable: it is stored with every open view. */
  kind: string
  /** What the buttons call it: "Close canvas". */
  noun: string
  icon: LucideIcon
  /** A hook naming the view in its bar and tab. */
  useTitle: (params: SnapParams) => string
  /** Its content, filling the box it lies in and mounted while the view moves between window, side panel and sidebar. Absent for a view its tab renders. */
  render?: (view: OpenView) => ReactNode
  /** The tab that shows it, default a `view` tab. */
  tabItem?: (params: SnapParams) => WorkspaceItem
  /** Stores what its content holds unsaved before the view closes, null when it holds no editor. False when it could not: the view stays and its content says why. */
  save?: (params: SnapParams) => Promise<boolean> | null
  /** False when `path` is no file, so moved and deleted files never match it. */
  showsFile?: boolean
  /** On the stage it has no bar, Escape closes it. A touch device keeps the bar. */
  isBarless?: boolean
  /** It lives large in a tab or in the left sidebar, and a `Ledge` takes it from one to the other: no button floats it. */
  hasLedge?: boolean
  /** Makes the view a mode: it opens in the left sidebar and closes together with what was opened from it. */
  sidebarTool?: SidebarTool
}

export interface SidebarTool {
  order: number
  /** Where its button lies: in a project's strip, the settings menu or a session's composer. */
  scope: "project" | "settings" | "composer"
  /** Opens it with Alt, from anywhere. */
  altKey?: string
  /** Lies below the inbox of sessions instead of covering it. */
  keepsInbox?: boolean
  /** What opens beside the tab together with the mode and stays when Escape closes the mode's other pages. */
  companion?: () => SnapViewKind
  /** False when it has nothing for the session in front: it then opens for a project only. Absent for always. */
  isOfferedToSession?: () => boolean
}

const kinds = new Map<string, SnapViewKind>()

export function defineSnapView(definition: SnapViewKind): SnapViewKind {
  kinds.set(definition.kind, definition)
  return definition
}

/** Close the view once its kind saved it, then call `onClosed`. It stays when the save is refused or it shows something else by then. */
export async function closeSavedView(view: OpenView, kind: SnapViewKind, onClosed?: () => void): Promise<void> {
  const saving = kind.save?.(view)
  // Without an editor nothing is awaited: the view closes within the click
  if (saving) {
    const isSaved = await saving
    const isStillShown = openViews.get().some((open) => open.id === view.id && open.path === view.path)
    if (!isSaved || !isStillShown) return
  }
  closeView(view.id)
  onClosed?.()
}

/** What a tab shows for the view, null for one only its own tab renders. */
export function viewTabItem(definition: SnapViewKind, params: SnapParams): WorkspaceItem | null {
  if (definition.tabItem) return definition.tabItem(params)
  if (!definition.render) return null
  return { kind: "view", view: definition.kind, path: params.path, projectSlug: params.projectSlug, viewTitle: params.title, viewRepo: params.repo, isFileView: definition.showsFile !== false }
}

/** The definition of an open view, undefined for one stored by a version that had another kind. */
export function snapViewKind(kind: string): SnapViewKind | undefined {
  return kinds.get(kind)
}

/** The kinds with a `sidebarTool`, in the order of their buttons. */
export function sidebarToolKinds(): SnapViewKind[] {
  return [...kinds.values()].filter((kind) => kind.sidebarTool).sort((first, second) => (first.sidebarTool?.order ?? 0) - (second.sidebarTool?.order ?? 0))
}

/** Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id. */
export function openSnapView({ kind }: SnapViewKind, params: SnapParams, rect?: SnapRect): string {
  return openView(kind, params, rect)
}
