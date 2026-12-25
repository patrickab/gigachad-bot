// A branch's changes as the diff components show them: one unified diff with per-file line counts (a factory task's, a thread
// workspace's) parsed into files (`parseBranchDiff`).
// - Consumes the backend's `TaskDiff` shape (the changed files with line counts, one diff without renames, the files left out of it for size)
import type { FactoryTaskDiff } from "@/lib/domain/factory"
import type { DiffStatus } from "@/lib/domain/files"
import { parsePatch } from "@/lib/diff"
import type { FilePatch } from "./useRootDiff"

/** One file of a branch's diff, shaped like a changed file of a root diff. */
export interface BranchDiffFile {
  path: string
  status: DiffStatus
  /** Line counts as git counts them (0 for a binary file). */
  added: number | null
  removed: number | null
  /** The diff leaves the file out because of its size. */
  isTooLarge: boolean
  /** The file's section of the diff text, its status when it is too large: an unchanged file keeps its parsed lines across refetches. */
  stamp: string
  patch: FilePatch
}

const FILE_HEADER = "diff --git "

/** Path after an `a/` or `b/` prefix of a `---` or `+++` line, undefined for `/dev/null`. */
function headerPath(section: string, prefix: string): string | undefined {
  const line = section.split("\n").find((candidate) => candidate.startsWith(prefix))
  const path = line?.slice(prefix.length).split("\t")[0]
  return path === undefined || path === "/dev/null" ? undefined : path.replace(/^[ab]\//, "")
}

/** A section's path: the new side, else the old one, else one half of `diff --git a/<path> b/<path>` (a binary file names no sides). */
function sectionPath(section: string): string {
  const named = headerPath(section, "+++ ") ?? headerPath(section, "--- ")
  if (named !== undefined) return named
  const both = section.split("\n", 1)[0].slice(FILE_HEADER.length)
  return both.slice("a/".length, (both.length - 1) / 2)
}

/** Read from the lines before the first hunk, where git names what happened to the file. */
function sectionStatus(section: string): DiffStatus {
  const header = section.split("\n@@", 1)[0]
  if (/^new file mode /m.test(header)) return "added"
  if (/^deleted file mode /m.test(header)) return "deleted"
  return "modified"
}

function stampOf(section: string | undefined, omittedStatus: DiffStatus | undefined): string {
  return section ?? omittedStatus ?? ""
}

function fileOf({ path, added, removed }: FactoryTaskDiff["files"][number], section: string | undefined, omittedStatus: DiffStatus | undefined): BranchDiffFile {
  const status = omittedStatus ?? (section === undefined ? "modified" : sectionStatus(section))
  const parsed = section === undefined ? [] : parsePatch(section)
  const lines = parsed.length > 0 ? parsed : null
  const stamp = stampOf(section, omittedStatus)
  return { path, status, added, removed, isTooLarge: omittedStatus !== undefined, stamp, patch: { lines, failed: false, stamp } }
}

/**
 * The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the
 * diff without renames, so one path names one section). Files in `omitted` are too large to show.
 * A file equal to one in `previous` (path, counts, stamp) is that same object, so its rendered lines are not rebuilt.
 */
export function parseBranchDiff({ diff, files, omitted = [] }: Pick<FactoryTaskDiff, "diff" | "files" | "omitted">, previous: readonly BranchDiffFile[] = []): BranchDiffFile[] {
  const sections = new Map(diff
    .split(/^(?=diff --git )/m)
    .filter((section) => section.startsWith(FILE_HEADER))
    .map((section) => [sectionPath(section), section]))
  const omittedStatuses = new Map(omitted.map(({ path, status }) => [path, status]))
  const known = new Map(previous.map((file) => [file.path, file]))
  return files.map((file) => {
    const section = sections.get(file.path)
    const shown = known.get(file.path)
    const omittedStatus = omittedStatuses.get(file.path)
    const same = shown && shown.stamp === stampOf(section, omittedStatus) && shown.added === file.added && shown.removed === file.removed
    return same ? shown : fileOf(file, section, omittedStatus)
  })
}
