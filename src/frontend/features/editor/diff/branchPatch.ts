// Parses the backend's answer about a branch's changes into the files the diff view shows.
import type { BranchChanges, DiffStatus } from "@/lib/domain/files"
import { parsePatch } from "@/lib/diff"
import type { FilePatch } from "./useRootDiff"

export interface BranchDiffFile {
  path: string
  status: DiffStatus
  // As git counts them: 0 for a binary file
  added: number | null
  removed: number | null
  isTooLarge: boolean
  // Equal while the file's part of the answer is unchanged
  stamp: string
  patch: FilePatch
}

const FILE_HEADER = "diff --git "

function headerPath(section: string, prefix: string): string | undefined {
  const line = section.split("\n").find((candidate) => candidate.startsWith(prefix))
  const path = line?.slice(prefix.length).split("\t")[0]
  return path === undefined || path === "/dev/null" ? undefined : path.replace(/^[ab]\//, "")
}

// A binary file names no sides, only `diff --git a/<path> b/<path>`
function sectionPath(section: string): string {
  const named = headerPath(section, "+++ ") ?? headerPath(section, "--- ")
  if (named !== undefined) return named
  const both = section.split("\n", 1)[0].slice(FILE_HEADER.length)
  return both.slice("a/".length, (both.length - 1) / 2)
}

function sectionStatus(section: string): DiffStatus {
  const header = section.split("\n@@", 1)[0]
  if (/^new file mode /m.test(header)) return "added"
  if (/^deleted file mode /m.test(header)) return "deleted"
  return "modified"
}

function stampOf(section: string | undefined, omittedStatus: DiffStatus | undefined): string {
  return section ?? omittedStatus ?? ""
}

function fileOf({ path, added, removed }: BranchChanges["files"][number], section: string | undefined, omittedStatus: DiffStatus | undefined): BranchDiffFile {
  const status = omittedStatus ?? (section === undefined ? "modified" : sectionStatus(section))
  const parsed = section === undefined ? [] : parsePatch(section)
  const lines = parsed.length > 0 ? parsed : null
  const stamp = stampOf(section, omittedStatus)
  return { path, status, added, removed, isTooLarge: omittedStatus !== undefined, stamp, patch: { lines, failed: false, stamp } }
}

/**
 * The answer's files in its order. What is unchanged since `previous` is not rendered again:
 * a file stays that same object, and `previous` itself is returned if the whole list is unchanged.
 */
// The backend takes the diff without renames, so one path names one section
export function parseBranchDiff({ diff, files, omitted = [] }: Pick<BranchChanges, "diff" | "files" | "omitted">, previous: BranchDiffFile[] = []): BranchDiffFile[] {
  const sections = new Map(diff
    .split(/^(?=diff --git )/m)
    .filter((section) => section.startsWith(FILE_HEADER))
    .map((section) => [sectionPath(section), section]))
  const omittedStatuses = new Map(omitted.map(({ path, status }) => [path, status]))
  const known = new Map(previous.map((file) => [file.path, file]))
  const next = files.map((file) => {
    const section = sections.get(file.path)
    const shown = known.get(file.path)
    const omittedStatus = omittedStatuses.get(file.path)
    const same = shown && shown.stamp === stampOf(section, omittedStatus) && shown.added === file.added && shown.removed === file.removed
    return same ? shown : fileOf(file, section, omittedStatus)
  })
  const isSameList = next.length === previous.length && next.every((file, index) => file === previous[index])
  return isSameList ? previous : next
}
