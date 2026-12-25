/**
 * The single state rule of a file of the map, by content only; pure, no I/O.
 *
 * - Consumes the NoteBaseline of ts/notes/versions.ts and the FileStatus of ts/notes/types.ts; used by ts/notes/read.ts
 * - Only direct imports count; a path absent from `contentHashes` (no file of the tree, or without content) counts as changed
 * - No commit is compared: content unchanged by a rebase or an amend keeps its state
 */
import type { NoteBaseline } from "./versions.ts";
import type { ContentHash, FileStatus } from "./types.ts";

/** A file of the read as the rule needs it. */
export interface FileFacts {
  hasHeader: boolean;
  /** Null: the file has no content (missing on disk, no regular file). */
  contentHash: ContentHash | null;
  /** The files of the tree it imports now. */
  imports: readonly string[];
}

/**
 * The state of a file from the baseline of the note its read shows (null: no note).
 *
 * `contentHashes` maps each path of the baseline's and the current imports that has content now to its hash.
 */
export function fileStatus(
  file: FileFacts,
  baseline: NoteBaseline | null,
  contentHashes: ReadonlyMap<string, ContentHash>,
): FileStatus {
  if (baseline === null) return file.hasHeader ? { state: "current" } : { state: "unexplored" };
  if (file.contentHash !== baseline.content) return { state: "stale" };
  const changedImports = changedImportsOf(file.imports, baseline, contentHashes);
  if (changedImports.length > 0) return { state: "check", changedImports };
  return { state: "current" };
}

/** The baseline's imports whose hash differs now, plus the imports the baseline lacks; sorted. */
function changedImportsOf(
  imports: readonly string[],
  baseline: NoteBaseline,
  contentHashes: ReadonlyMap<string, ContentHash>,
): string[] {
  const changedBaselineImports = Object.entries(baseline.imports)
    .filter(([path, hash]) => contentHashes.get(path) !== hash)
    .map(([path]) => path);
  const newImports = imports.filter((path) => !Object.hasOwn(baseline.imports, path));
  return [...new Set([...changedBaselineImports, ...newImports])].sort();
}
