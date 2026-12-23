// A branch's changes as the diff components show them: one unified diff with per-file line counts (a factory task's, a thread
// workspace's) parsed into files (`parseBranchDiff`), and the message a review of it sends (`formatBranchReview`).
// - Consumes the backend's `TaskDiff` shape (the changed files with line counts, one diff without renames)
import type { FactoryTaskDiff } from "@/lib/domain/factory"
import type { DiffStatus } from "@/lib/domain/files"
import { parsePatch } from "@/lib/diff"
import type { ReviewNote } from "./review"
import type { FilePatch } from "./useRootDiff"

/** One file of a branch's diff, shaped like a changed file of a root diff. */
export interface BranchDiffFile {
  path: string
  status: DiffStatus
  /** Line counts as git counts them (0 for a binary file). */
  added: number | null
  removed: number | null
  /** The file's section of the diff text, "" when the diff was cut before it: an unchanged file keeps its parsed lines across refetches. */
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

function fileOf({ path, added, removed }: FactoryTaskDiff["files"][number], section: string | undefined): BranchDiffFile {
  const parsed = section === undefined ? [] : parsePatch(section)
  const lines = parsed.length > 0 ? parsed : null
  const stamp = section ?? ""
  return { path, status: section === undefined ? "modified" : sectionStatus(section), added, removed, stamp, patch: { lines, failed: false, stamp } }
}

/**
 * The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the
 * diff without renames, so one path names one section). A file equal to one in `previous` (path, counts, section) is
 * that same object, so its rendered lines are not rebuilt.
 */
export function parseBranchDiff({ diff, files }: Pick<FactoryTaskDiff, "diff" | "files">, previous: readonly BranchDiffFile[] = []): BranchDiffFile[] {
  const sections = new Map(diff
    .split(/^(?=diff --git )/m)
    .filter((section) => section.startsWith(FILE_HEADER))
    .map((section) => [sectionPath(section), section]))
  const known = new Map(previous.map((file) => [file.path, file]))
  return files.map((file) => {
    const section = sections.get(file.path)
    const shown = known.get(file.path)
    const same = shown && shown.stamp === (section ?? "") && shown.added === file.added && shown.removed === file.removed
    return same ? shown : fileOf(file, section)
  })
}

/** A fence longer than any backtick run in `text`, so the quoted line cannot close it. */
function fenceFor(text: string): string {
  const longest = Math.max(0, ...(text.match(/`+/g) ?? []).map((run) => run.length))
  return "`".repeat(Math.max(3, longest + 1))
}

/**
 * The message of a review: a first line, then one block per comment in path and line order: `path:line`, the quoted
 * line as a fenced snippet, the comment. A comment keeps the line it was written on, also when the diff moved since.
 */
export function formatBranchReview(notes: readonly ReviewNote[]): string {
  const blocks = [...notes]
    .sort((a, b) => a.path.localeCompare(b.path) || a.line - b.line)
    .map((note) => {
      const fence = fenceFor(note.lineText)
      return [`${note.path}:${note.line}`, fence, note.lineText, fence, note.comment].join("\n")
    })
  return ["Review of the diff:", ...blocks].join("\n\n")
}
