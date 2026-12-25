// Project wire types (aliases of the backend's schema, a few fields narrowed for the UI) and project lookups.
// - Narrowed: a kanban card's `state` (a plain string on the wire) and a document's `children` (untyped on the wire)
import type { components } from "@/lib/client/generated/openapi"
import type { FileTreeNode } from "@/lib/domain/files"

type Schemas = components["schemas"]

/**
 * A project file; `name` is its display name, else its file name.
 * A folder entry (`mime` "inode/directory", a promoted LaTeX project) carries its file tree in `children`, null for a file.
 * A PDF's extraction, listed in a project, names the PDF's path in `extraction_of`.
 */
export type ProjectDocument = Omit<Schemas["FileMeta"], "children"> & {
  children?: FileTreeNode[] | null
  extraction_of?: Schemas["ListedDocument"]["extraction_of"]
}

export type KanbanColumnId = "backlog" | "doing" | "done"

export type KanbanCard = Schemas["KanbanCard"] & { state: KanbanColumnId }

export type ProjectData = Omit<Schemas["ProjectData"], "kanban"> & { kanban: KanbanCard[] }

/**
 * A listed project; `file_names` holds the display names it gives its files, by path (a file shown under its own name has none).
 * `folder` is its folder on disk: `linked_root`, what the user linked, else the mount named like its slug.
 */
export type ProjectListItem = Schemas["ProjectListItem"]

/** What a display-name lookup reads of a listed project. */
type ProjectDisplayNames = { slug: string; file_names?: ProjectListItem["file_names"] }

/** The display name project `slug` gives its file `path`, undefined when it has none. */
export function displayName(projects: ProjectDisplayNames[], slug: string | null | undefined, path: string): string | undefined {
  return slug ? projects.find((project) => project.slug === slug)?.file_names?.[path] : undefined
}
