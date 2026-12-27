// The kinds of views that float and snap: a feature describes its view once with `defineSnapView` and opens it anywhere with `openSnapView`.
// - The registry finds a kind again after a reload, so the app imports every definition at its start; `render` loads its content on demand
import type { ReactNode } from "react"
import type { LucideIcon } from "lucide-react"
import type { WorkspaceItem } from "@/contexts/TabContext"
import { openView, type OpenView, type SnapParams, type SnapRect } from "./openViews"

export interface SnapViewKind {
  /** Unique and stable: it is stored with every open view. */
  kind: string
  /** What the buttons call it: "Close canvas". */
  noun: string
  icon: LucideIcon
  /** A hook naming the view in its bar and tab. */
  useTitle: (params: SnapParams) => string
  /** Its content, filling the box it lies in. It stays mounted while the view moves between window, side panel and sidebar. Absent for a view its tab renders (`OwnSnapContent`). */
  render?: (view: OpenView) => ReactNode
  /** Its content puts controls into the frame's bar (`InSnapBar`). */
  hasControls?: boolean
  /** The tab that shows it, for a kind with a surface of its own; every other one fills a `view` tab (`viewTabItem`). */
  tabItem?: (params: SnapParams) => WorkspaceItem
  /** False when `path` is no file, so moved and deleted files never match it. */
  showsFile?: boolean
  /** Gives the view a button in the left sidebar's head, where it then opens (`sidebarTools.ts`). */
  sidebarTool?: SidebarTool
}

export interface SidebarTool {
  /** Its button's place among the others. */
  order: number
  /** Size in px of the window it first gets when it is taken out of the sidebar. */
  windowSize: { width: number; height: number }
}

const kinds = new Map<string, SnapViewKind>()

export function defineSnapView(definition: SnapViewKind): SnapViewKind {
  kinds.set(definition.kind, definition)
  return definition
}

/** What a tab shows for the view, null for one only its own tab renders. */
export function viewTabItem(definition: SnapViewKind, params: SnapParams): WorkspaceItem | null {
  if (definition.tabItem) return definition.tabItem(params)
  if (!definition.render) return null
  return { kind: "view", view: definition.kind, path: params.path, projectSlug: params.projectSlug, viewTitle: params.title, isFileView: definition.showsFile !== false }
}

/** The definition of an open view, undefined for one stored by a version that had another kind. */
export function snapViewKind(kind: string): SnapViewKind | undefined {
  return kinds.get(kind)
}

/** The kinds with a button in the sidebar's head, in their order. */
export function sidebarToolKinds(): SnapViewKind[] {
  return [...kinds.values()].filter((kind) => kind.sidebarTool).sort((first, second) => (first.sidebarTool?.order ?? 0) - (second.sidebarTool?.order ?? 0))
}

/** Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id. */
export function openSnapView({ kind }: SnapViewKind, params: SnapParams, rect?: SnapRect): string {
  return openView(kind, params, rect)
}
