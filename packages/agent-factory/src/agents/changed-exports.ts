/**
 * Adds to a reviewer's map which files and tests outside its diff use the exports the diff changed or removed, as they
 * stood at the diff's base. Adds nothing when there are none; a failure to compute them is named in the text, never thrown.
 */
import { readFileUsages, renderFileUsages, repoStoreName, type FileInterface, type FileUsage } from "memory-store/repo-map";
import type { MapContext } from "./context-map.ts";
import type { MapUseTarget } from "./map-use.ts";
import { git, type TaskDiff } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { errorText } from "../base/util.ts";
import { sections } from "../task/diff-pages.ts";

const HEADING = "## Users and tests of changed exports";
const EXPLANATION =
  "What the diff changes or removes, as it was at the diff's base (line numbers too), with its users outside the diff: they may break where the diff does not show it.";
/** The old side of a hunk's header: `@@ -<start>[,<count>] `. */
const HUNK_OLD_SIDE = /^@@ -(\d+)(?:,(\d+))? /gm;

/** Lines of a file's old side a hunk removes; for a pure insertion `first` is one above `last`, the line it follows. */
type OldLines = { first: number; last: number };

/** `map` with the usages of the exports `diff` changes added after its views; `dir` is a checkout of the diff's new side. */
export async function withChangedExports(map: MapContext, dir: string, diff: Pick<TaskDiff, "base" | "paths">): Promise<MapContext> {
  const { text, delivered } = await changedExports(dir, diff);
  if (text === null) return map;
  const views = map.inputs.mapViews === undefined ? [] : [map.inputs.mapViews.trimEnd()];
  const mapViews = [...views, `${HEADING}\n\n${text}`].join("\n\n");
  return { inputs: { ...map.inputs, mapViews }, delivered: [...map.delivered, ...delivered] };
}

async function changedExports(dir: string, { base, paths }: Pick<TaskDiff, "base" | "paths">): Promise<{ text: string | null; delivered: MapUseTarget[] }> {
  try {
    const usages = await readFileUsages(dir, paths, { store: await repoStoreName(dir), commit: base });
    const pathsInDiff = new Set(paths);
    const usedOutside = [...usages.values()].map((usage) => usageOutsideDiff(usage, pathsInDiff)).filter(hasExports);
    const oldLinesByPath = await changedOldLines(dir, base, usedOutside.map((usage) => usage.path));
    const shown = usedOutside.map((usage) => withTouchedExports(usage, oldLinesByPath.get(usage.path) ?? [])).filter(hasExports);
    if (shown.length === 0) return { text: null, delivered: [] };
    const shownPaths = shown.map((usage) => usage.path);
    const rendered = renderFileUsages(shownPaths, new Map(shown.map((usage) => [usage.path, usage])));
    const delivered = shownPaths.map((path): MapUseTarget => ({ target: "file", path, level: "usage", state: null }));
    return { text: `${EXPLANATION}\n\n${rendered}`, delivered };
  } catch (error) {
    return { text: `They could not be computed (${errorText(error)}).\n`, delivered: [] };
  }
}

/** The old-side lines the hunks of each of `paths` touch between `base` and HEAD of `dir`. */
async function changedOldLines(dir: string, base: string, paths: readonly string[]): Promise<Map<string, OldLines[]>> {
  if (paths.length === 0) return new Map();
  // Without context lines a hunk's header holds exactly what it touches, whatever the user's git config says.
  const patch = await git(runCommand, dir, [
    "--literal-pathspecs", "-c", "core.quotePath=false", "diff", "--no-color", "--no-ext-diff", "--no-renames", "--unified=0", "--inter-hunk-context=0",
    "--src-prefix=a/", "--dst-prefix=b/", base, "HEAD", "--", ...paths,
  ]);
  return new Map(sections(patch).map(({ path, text }) => [path, [...text.matchAll(HUNK_OLD_SIDE)].map(oldLinesOf)]));
}

function oldLinesOf([, start, count = "1"]: RegExpMatchArray): OldLines {
  const lineCount = Number(count);
  const isInsertion = lineCount === 0;
  const first = isInsertion ? Number(start) + 1 : Number(start);
  return { first, last: first + lineCount - 1 };
}

const hasExports = (usage: FileUsage): boolean => usage.exports.length > 0;

/** `usage` with only the users and tests outside the diff, and only the exports that have such a user. */
function usageOutsideDiff(usage: FileUsage, pathsInDiff: ReadonlySet<string>): FileUsage {
  const outside = (files: readonly string[]) => files.filter((file) => !pathsInDiff.has(file));
  const exports = usage.exports
    .map((offered) => ({ ...offered, usedBy: outside(offered.usedBy), handedOnBy: outside(offered.handedOnBy) }))
    .filter(({ usedBy, handedOnBy }) => usedBy.length + handedOnBy.length > 0);
  return {
    ...usage,
    exports,
    importedBy: outside(usage.importedBy),
    wholeFileImportedBy: outside(usage.wholeFileImportedBy),
    tests: outside(usage.tests),
    // A count alone cannot tell which of these tests lie in the diff.
    indirectTestCount: 0,
  };
}

function withTouchedExports(usage: FileUsage, oldLines: readonly OldLines[]): FileUsage {
  return { ...usage, exports: usage.exports.filter(({ row }) => isTouched(row, oldLines)) };
}

function isTouched({ line, endLine }: FileInterface, oldLines: readonly OldLines[]): boolean {
  if (line === null || endLine === null) return false;
  return oldLines.some(({ first, last }) => first <= endLine && last >= line);
}
