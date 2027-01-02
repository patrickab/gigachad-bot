// Which files the workbench opens, and where its files move when a project is renamed.
import { extOf } from "@/lib/paths"

export type WorkbenchKind = "latex" | "markdown"

export const WORKBENCH_KINDS: readonly WorkbenchKind[] = ["latex", "markdown"]

const LATEX_EXTENSIONS: readonly string[] = ["tex", "bib", "sty", "cls"]

export function workbenchKindOf(path: string): WorkbenchKind | null {
  const ext = extOf(path)
  if (LATEX_EXTENSIONS.includes(ext)) return "latex"
  if (ext === "md") return "markdown"
  return null
}

/** Takes a storage key or disk path and the kinds that can open. Notes (`note/<name>`) stay in the document editor. */
export function opensInWorkbench(path: string, available: readonly WorkbenchKind[] = WORKBENCH_KINDS): boolean {
  const kind = workbenchKindOf(path)
  return kind !== null && available.includes(kind) && !path.startsWith("note/")
}

/**
 * Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. Only a path below
 * `workbench/<kind>/<slug>/` changes, so a root or file merely named like these folders stays.
 */
export function relocatedWorkbenchPath(path: string, oldSlug: string, newSlug: string): string {
  const segments = path.split("/")
  const slugAt = segments.findLastIndex((segment, index) =>
    index >= 2
    && index < segments.length - 1
    && segment === oldSlug
    && segments[index - 2] === "workbench"
    && WORKBENCH_KINDS.some((kind) => kind === segments[index - 1]))
  if (slugAt < 0) return path
  segments[slugAt] = newSlug
  return segments.join("/")
}

/** `path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path stays. */
export function relocatedProjectPath(path: string, oldSlug: string, newSlug: string): string {
  const stored = `project/${oldSlug}/`
  if (path.startsWith(stored)) return `project/${newSlug}/${path.slice(stored.length)}`
  // The closing slash makes the project's own folder count as one inside the workbench
  return relocatedWorkbenchPath(`${path}/`, oldSlug, newSlug).slice(0, -1)
}

/** Whether renaming the project `slug` moves the file at `path`: a stored, architecture or workbench file of it. */
export function isPathOfProject(path: string, slug: string): boolean {
  return path.startsWith(`graph/${slug}/`) || relocatedProjectPath(path, slug, "") !== path
}
