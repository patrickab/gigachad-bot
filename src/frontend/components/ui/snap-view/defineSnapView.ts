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
  /** What a tab of its own shows; without it the view has none. */
  tabItem?: (params: SnapParams) => WorkspaceItem
  /** False when `path` is no file, so moved and deleted files never match it. */
  showsFile?: boolean
}

const kinds = new Map<string, SnapViewKind>()

export function defineSnapView(definition: SnapViewKind): SnapViewKind {
  kinds.set(definition.kind, definition)
  return definition
}

/** The definition of an open view, undefined for one stored by a version that had another kind. */
export function snapViewKind(kind: string): SnapViewKind | undefined {
  return kinds.get(kind)
}

/** Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id. */
export function openSnapView({ kind }: SnapViewKind, params: SnapParams, rect?: SnapRect): string {
  return openView(kind, params, rect)
}
