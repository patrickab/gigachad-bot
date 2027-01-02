// What the workspace knows about each kind of tab item: whether it holds a file, when two items are the same, what counts as work in it,
// what the performance records call it, which sidebar row stands for it, and how it is named.
// Imports no components, so the pure tab logic loads none.
import type { WorkspaceItem } from "@/contexts/TabContext"
import { parseFactoryPath } from "@/features/factory/items"
import { sessionRowId } from "@/lib/domain/threads"
import { workbenchKindOf } from "@/lib/domain/workbench"
import { baseName } from "@/lib/paths"
import type { InteractionName, Surface } from "@/lib/perf"

/** The display name project `slug` gives its file `path`, if any. */
export type ShownName = (slug: string | null, path: string) => string | undefined

interface NameContext {
  /** The tab's title. */
  title: string | null
  shownName: ShownName
}

export interface ItemKind {
  /** The item's `path` is a file the tab holds: opening it again switches to the tab, renaming moves it and deleting closes it. */
  holdsFile: boolean
  /** Equal for two items of the kind that show the same: opening one switches to the tab of the other. Null for an item that may open twice. */
  identity: (item: WorkspaceItem) => string | null
  /** The input that counts as work in the tab; null when its view marks the work itself or never. */
  activity: "keystroke" | "edit" | null
  /** What the performance records call the shown item; null where its view names its surface itself. */
  surface: (item: WorkspaceItem) => Surface | null
  /** The wait to record when the item opens; null without a view that would end one. An agent thread's depends on its live state: `TabManager` records it. */
  opening: (item: WorkspaceItem) => { name: InteractionName; key?: string } | null
  /** Id of the sidebar row that stands for the item, null without one. */
  sidebarRow: (item: WorkspaceItem) => string | null
  /** Category and name in the tab strip and pickers. */
  location: (item: WorkspaceItem, context: NameContext) => { category: string; file: string }
}

/** Id of the row of the project's plugin `name`. */
export const pluginRowId = (projectSlug: string, name: string) => `project:${projectSlug}:plugin:${name}`

const none = () => null
const pathOf = (item: WorkspaceItem) => item.path
const fileOpening = (item: WorkspaceItem) => ({ name: "open_file" as const, key: item.path })

/** The session of a tab saved before agent threads existed has an id of its own, never a thread's. */
function piIdentity({ pi }: WorkspaceItem): string | null {
  if (pi?.threadId) return `thread:${pi.threadId}`
  return pi?.sessionId ? `session:${pi.sessionId}` : null
}

const itemName = (item: WorkspaceItem, { shownName }: NameContext) => shownName(item.projectSlug, item.path) ?? baseName(item.path)
const piName = (item: WorkspaceItem, { title }: NameContext) => title ?? (item.pi ? baseName(item.pi.repo) : "Pi")
const viewName = (item: WorkspaceItem) => item.viewName ?? item.viewTitle ?? baseName(item.path)

/** Whether `item` holds a file: by its kind, or as a view of one. */
export const holdsFile = (item: WorkspaceItem): boolean => ITEM_KINDS[item.kind].holdsFile || item.isFileView === true

export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind> = {
  canvas: {
    holdsFile: true,
    identity: pathOf,
    activity: "keystroke",
    surface: () => "canvas",
    opening: fileOpening,
    sidebarRow: pathOf,
    location: (item, context) => ({ category: "canvases", file: itemName(item, context) }),
  },
  architecture: {
    holdsFile: false,
    identity: none,
    activity: "keystroke",
    surface: () => "canvas",
    opening: none,
    sidebarRow: none,
    location: () => ({ category: "architecture", file: "System overview" }),
  },
  document: {
    holdsFile: true,
    identity: pathOf,
    activity: "edit",
    surface: () => "document",
    opening: fileOpening,
    sidebarRow: pathOf,
    location: (item, context) => ({ category: "files", file: itemName(item, context) }),
  },
  diff: {
    holdsFile: false,
    identity: none,
    activity: null,
    surface: none,
    opening: () => ({ name: "open_diff" }),
    sidebarRow: none,
    location: (item) => ({ category: "diff", file: baseName(item.path) }),
  },
  changelog: {
    holdsFile: false,
    identity: none,
    activity: null,
    surface: () => "other",
    opening: none,
    sidebarRow: none,
    location: (item) => ({ category: "changelog", file: baseName(item.path) }),
  },
  workbench: {
    holdsFile: true,
    identity: pathOf,
    activity: "edit",
    surface: () => "workbench",
    opening: fileOpening,
    sidebarRow: pathOf,
    location: (item) => ({ category: workbenchKindOf(item.path) ?? "files", file: baseName(item.path) }),
  },
  pi: {
    holdsFile: false,
    identity: piIdentity,
    activity: null,
    surface: (item) => piIdentity(item) ? null : "start",
    opening: none,
    sidebarRow: ({ pi }) => pi?.threadId ? sessionRowId(pi.threadId) : null,
    location: (item, context) => ({ category: "code", file: piName(item, context) }),
  },
  factory: {
    holdsFile: false,
    identity: none,
    activity: null,
    surface: (item) => parseFactoryPath(item.path).taskId ? "task" : null,
    opening: (item) => parseFactoryPath(item.path).taskId ? null : { name: "open_board" },
    sidebarRow: none,
    location: (item) => {
      const { repo, taskId } = parseFactoryPath(item.path)
      return { category: "factory", file: taskId ? "task" : baseName(repo) }
    },
  },
  plugin: {
    holdsFile: false,
    identity: (item) => JSON.stringify([item.projectSlug, item.path]),
    activity: null,
    surface: () => "plugin",
    opening: none,
    sidebarRow: (item) => item.projectSlug && pluginRowId(item.projectSlug, item.path),
    location: (item) => ({ category: "plugins", file: item.pluginTitle ?? item.path }),
  },
  view: {
    holdsFile: false,
    identity: (item) => JSON.stringify([item.view, item.viewRepo, item.path]),
    activity: null,
    surface: () => "other",
    opening: none,
    sidebarRow: none,
    location: (item) => ({ category: "views", file: viewName(item) }),
  },
}
