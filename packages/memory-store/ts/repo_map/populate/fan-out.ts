/**
 * The notes pass's files and scouts: tells which files need a note, packs each group, runs one scout per group through
 * the scout engine, checks the group's files through repo-map, and gives every group with missed files exactly one
 * retry for those files, unless its scout may still run.
 *
 * - Consumes `runScoutJobs` of ../scouting/scout-rounds.ts (factory call, concurrency, rounds), `writeGroupPack` of
 *   ../scouting/pack.ts and `noteStates` of repo-map
 * - Provides `populationCandidates`, `populateGroups` and `scoutConcern`, used by populate; re-exports MAX_CONCURRENT_SCOUTS
 * - Candidates are the snapshot's files without a note or with a stale one (`needsNote`): a header comment makes a file
 *   `current` but stores no content hash, so only a note gives a staleness check; state `check` alone is no candidate.
 *   Under `--rewrite` every file of the snapshot is one, whatever its state. The snapshot already leaves out test files
 *   and `.repomapignore` paths
 * - Invariants: those of the engine; a group's pack goes to `<workDirectory>/group-<index>`, its retry's to `-retry`
 * - A file is missed while it needs a note or its note still has the version named in `replacedNoteVersions`
 *   (`--rewrite`: a rewritten file is current before its scout runs, so its state alone cannot show a skipped file)
 */
import { join } from "node:path";
import { noteStates, type FileEntry } from "../index.ts";
import { writeGroupPack } from "../scouting/pack.ts";
import { runScoutJobs, type ScoutPass } from "../scouting/scout-rounds.ts";
import type { Group, GroupPack } from "../scouting/types.ts";
import type { GroupOutcome } from "./types.ts";

export { MAX_CONCURRENT_SCOUTS } from "../scouting/scout-rounds.ts";

export interface FanOutOptions {
  repositoryDir: string;
  groups: readonly Group[];
  workDirectory: string;
  factoryCommand: string;
  /** path -> the note version a scout must replace; empty without `--rewrite`. */
  replacedNoteVersions: ReadonlyMap<string, string>;
}

/** Whether `file` lacks a note or its note is stale. */
function needsNote(file: FileEntry): boolean {
  return file.note === null || file.status.state === "stale";
}

/** Paths of the snapshot's files that need a note, or with isRewrite of all its files, sorted by code unit. */
export function populationCandidates(files: readonly FileEntry[], isRewrite: boolean): string[] {
  const candidates = isRewrite ? files : files.filter(needsNote);
  return candidates.map((file) => file.path).sort();
}

/** Packs every group, runs one scout per group, checks, retries once per group with missed files, checks again. Outcomes in group order. */
export async function populateGroups(options: FanOutOptions): Promise<GroupOutcome[]> {
  const { repositoryDir, groups, workDirectory, factoryCommand, replacedNoteVersions } = options;
  const notesPass: ScoutPass = {
    repositoryDir,
    factoryCommand,
    prepare: async (paths, deliveryDirectory) => {
      const pack = await writeGroupPack(repositoryDir, paths, deliveryDirectory);
      const isRewrite = paths.some((path) => replacedNoteVersions.has(path));
      return { concern: scoutConcern(paths, pack, isRewrite) };
    },
    missedOf: (paths) => missedPaths(repositoryDir, paths, replacedNoteVersions),
  };
  const jobs = groups.map((group) => ({ paths: pathsOf(group), deliveryDirectory: join(workDirectory, `group-${group.index}`) }));
  const jobOutcomes = await runScoutJobs(notesPass, jobs);
  return groups.map((group, groupIndex) => ({ group, ...jobOutcomes[groupIndex] }));
}

/** The whole text a scout gets; isRewrite: some of the files have notes the scout must replace. */
export function scoutConcern(paths: readonly string[], pack: GroupPack, isRewrite: boolean): string {
  return [
    `Write one repo-map file note for each of these ${paths.length} files:`,
    ...paths.map((path) => `- ${path}`),
    "",
    "Their source is packed into these part files; read each whole, in this order (each fits one Read call):",
    ...pack.partPaths.map((partPath) => `- ${partPath}`),
    "",
    "- The first part starts with each file's content hash, one line `<path>\\t<contentHash>` per file",
    "- Read these parts and nothing else of the source, unless a file's content is cut off in the pack",
    "- Write the notes with the batched `notes` mode of `map_write`, passing each file's content hash from that list;"
      + " when your `map_write` has no `notes` mode, write one note per call",
    "- When a file has a header comment, the note agrees with it or corrects it from the source; never copy it blindly",
    ...(isRewrite ? [REWRITE_RULE] : []),
    ...entryLineRules(pack.entryCandidates),
    "- Follow the writer rules your tool carries",
    "",
  ].join("\n");
}

const REWRITE_RULE = "- These files' notes were written under earlier rules: write each one anew from the source, never confirm it";

/** What the concern says about a note's `entry` line; the candidates are named only when the pack has some. */
function entryLineRules(entryCandidates: readonly string[]): string[] {
  const entryLineRule = "- Write a note's `entry` line (one line: what a reader enters the system through here) only where the file"
    + " is an entry point; every other note gets none";
  if (entryCandidates.length === 0) return [entryLineRule];
  return [
    entryLineRule,
    "- The entry-point candidates of this pack, the files nothing in the map imports: "
      + entryCandidates.join(", ")
      + "; a candidate that is no entry point gets no entry line",
  ];
}

function pathsOf(group: Group): string[] {
  return group.files.map((file) => file.path);
}

/** Those of `paths` that still need a note, keep a note version to replace or are absent from repo-map's answer, in the given order. */
async function missedPaths(
  repositoryDir: string,
  paths: readonly string[],
  replacedNoteVersions: ReadonlyMap<string, string>,
): Promise<string[]> {
  const entries = await noteStates(repositoryDir, paths);
  const isWritten = (entry: FileEntry) => !needsNote(entry) && !isNoteToReplace(entry, replacedNoteVersions);
  const writtenPaths = new Set(entries.filter(isWritten).map((entry) => entry.path));
  return paths.filter((path) => !writtenPaths.has(path));
}

function isNoteToReplace(entry: FileEntry, replacedNoteVersions: ReadonlyMap<string, string>): boolean {
  const replacedVersion = replacedNoteVersions.get(entry.path);
  return replacedVersion !== undefined && entry.note?.version === replacedVersion;
}
