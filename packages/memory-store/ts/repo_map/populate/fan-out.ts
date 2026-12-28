/**
 * The notes pass of `repo-map populate`: tells which files need a note and has one scout per group of files write them,
 * with one retry for the files missed.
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

// Not by state alone: a header comment makes a file current, yet only a note can go stale
function needsNote(file: FileEntry): boolean {
  return file.note === null || file.status.state === "stale";
}

/** The sorted paths of the files that need a note, with `isRewrite` of all files. */
export function populationCandidates(files: readonly FileEntry[], isRewrite: boolean): string[] {
  const candidates = isRewrite ? files : files.filter(needsNote);
  return candidates.map((file) => file.path).sort();
}

/** Outcomes in group order. */
export async function populateGroups(options: FanOutOptions): Promise<GroupOutcome[]> {
  const { repositoryDir, groups, workDirectory, factoryCommand, replacedNoteVersions } = options;
  const notesPass: ScoutPass = {
    repositoryDir,
    factoryCommand,
    prepare: async (paths, deliveryDirectory) => {
      const pack = await writeGroupPack(repositoryDir, paths, deliveryDirectory);
      const isRewrite = paths.some((path) => replacedNoteVersions.has(path));
      return { task: notesTask(paths, pack, isRewrite) };
    },
    missedOf: (paths) => missedPaths(repositoryDir, paths, replacedNoteVersions),
  };
  const jobs = groups.map((group) => ({ paths: pathsOf(group), deliveryDirectory: join(workDirectory, `group-${group.index}`) }));
  const jobOutcomes = await runScoutJobs(notesPass, jobs);
  return groups.map((group, groupIndex) => ({ group, ...jobOutcomes[groupIndex] }));
}

/** `isRewrite`: some of the files have notes the scout must replace. */
function notesTask(paths: readonly string[], pack: GroupPack, isRewrite: boolean): string {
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

/** Those of `paths` that still need a note or keep a note version to replace, in the given order. */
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
