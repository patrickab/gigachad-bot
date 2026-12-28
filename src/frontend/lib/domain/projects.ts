// Project types as the backend answers them, and the lookup of a file's display name.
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
 * `file_names` holds the display names the project gives its files, by path. `folder` is its folder on disk:
 * `linked_root`, what the user linked, else the mount named like its slug.
 */
export type ProjectListItem = Schemas["ProjectListItem"]

type ProjectDisplayNames = { slug: string; file_names?: ProjectListItem["file_names"] }

/** The display name project `slug` gives its file `path`, undefined when it has none. */
export function displayName(projects: ProjectDisplayNames[], slug: string | null | undefined, path: string): string | undefined {
  return slug ? projects.find((project) => project.slug === slug)?.file_names?.[path] : undefined
}
