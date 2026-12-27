/** Decides the state of a file of the map by comparing contents, never commits: a rebase that changes no content changes no state. */
import type { NoteBaseline } from "./versions.ts";
import type { ContentHash, FileStatus } from "./types.ts";

export interface FileFacts {
  hasHeader: boolean;
  /** Null: the file has no content (missing on disk, no regular file). */
  contentHash: ContentHash | null;
  imports: readonly string[];
}

/** The state of a file whose note has `baseline` (null: no note); an import missing from `contentHashes`, its hash now, counts as changed. */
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
