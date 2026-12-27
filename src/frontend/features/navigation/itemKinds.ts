// What the workspace knows about each kind of tab item, in one table: whether it holds a file, what counts as work in it, and
// how the tab strip and pickers name it. A new kind is one entry here, its surface in TabContext's `SURFACE_OF`, and its body in WorkspaceSurface.
// - Pure: no components, so the tab logic (`tabs.ts`) and its tests load none
import type { WorkspaceItem } from "@/contexts/TabContext"
import { parseFactoryPath } from "@/features/factory/items"
import { workbenchKindOf } from "@/lib/domain/workbench"
import { baseName } from "@/lib/paths"

/** The display name project `slug` gives its file `path`, if any. */
export type ShownName = (slug: string | null, path: string) => string | undefined

/** What an item is named by: `title` is its tab's title, null without one. */
interface NameContext {
  title: string | null
  shownName: ShownName
}

export interface ItemKind {
  /** The item's `path` is a file the tab holds: opening it again switches to the tab, renaming moves it and deleting closes it. */
  holdsFile: boolean
  /** The input that marks the tab as worked in, for the tab picker's order; null when the surface marks it itself or never. */
  activity: "keystroke" | "edit" | null
  /** Category and name in the tab strip and pickers. */
  location: (item: WorkspaceItem, context: NameContext) => { category: string; file: string }
  /** Description for screen readers, known without the item's surface: a restored tab mounts it only when first shown. */
  label: (item: WorkspaceItem, context: NameContext) => string
}

/** The name a canvas or document item shows: its project's display name, else its file name. */
const itemName = (item: WorkspaceItem, { shownName }: NameContext) => shownName(item.projectSlug, item.path) ?? baseName(item.path)
const piName = (item: WorkspaceItem, { title }: NameContext) => title ?? (item.pi ? baseName(item.pi.repo) : "Pi")
const viewName = (item: WorkspaceItem) => item.viewName ?? item.viewTitle ?? baseName(item.path)

/** Whether `item` holds a file: by its kind, or as a view of one. */
export const holdsFile = (item: WorkspaceItem): boolean => ITEM_KINDS[item.kind].holdsFile || item.isFileView === true

export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind> = {
  canvas: {
    holdsFile: true,
    activity: "keystroke",
    location: (item, context) => ({ category: "canvases", file: itemName(item, context) }),
    label: itemName,
  },
  architecture: {
    holdsFile: false,
    activity: "keystroke",
    location: () => ({ category: "architecture", file: "System overview" }),
    label: () => "Architecture",
  },
  document: {
    holdsFile: true,
    activity: "edit",
    location: (item, context) => ({ category: "files", file: itemName(item, context) }),
    label: itemName,
  },
  diff: {
    holdsFile: false,
    activity: null,
    location: (item) => ({ category: "diff", file: baseName(item.path) }),
    label: itemName,
  },
  changelog: {
    holdsFile: false,
    activity: null,
    location: (item) => ({ category: "changelog", file: baseName(item.path) }),
    label: itemName,
  },
  workbench: {
    holdsFile: true,
    activity: "edit",
    location: (item) => ({ category: workbenchKindOf(item.path) ?? "files", file: baseName(item.path) }),
    label: (item) => baseName(item.path),
  },
  pi: {
    holdsFile: false,
    activity: null,
    location: (item, context) => ({ category: "code", file: piName(item, context) }),
    label: piName,
  },
  factory: {
    holdsFile: false,
    activity: null,
    location: (item) => {
      const { repo, taskId } = parseFactoryPath(item.path)
      return { category: "factory", file: taskId ? "task" : baseName(repo) }
    },
    label: () => "Factory",
  },
  plugin: {
    holdsFile: false,
    activity: null,
    location: (item) => ({ category: "plugins", file: item.pluginTitle ?? item.path }),
    label: (item) => item.pluginTitle ?? item.path,
  },
  view: {
    holdsFile: false,
    activity: null,
    location: (item) => ({ category: "views", file: viewName(item) }),
    label: viewName,
  },
}
