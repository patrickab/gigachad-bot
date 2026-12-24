/**
 * Shapes shared by the populate modules (types only, no behaviour).
 *
 * - Consumes nothing
 * - Provides the data shapes that measure, split, pack, fan-out, populate and report pass around
 */

/** A file of the map with its Repomix token count; path repository-relative POSIX. */
export interface SizedFile {
  path: string;
  tokens: number;
}

/** files sorted by path (code unit); skipped: candidates Repomix left out, sorted; tooLarge: files no scout can read whole, sorted. */
export interface Measurement {
  files: SizedFile[];
  skipped: string[];
  tooLarge: SizedFile[];
}

/** index 1-based in run order; parts: the labels of its parts in tree order; files in tree order; tokens: their sum. */
export interface Group {
  index: number;
  parts: string[];
  files: SizedFile[];
  tokens: number;
}

/** directory: absolute, outside the repository; partPaths: absolute, in reading order; entryCandidates: the packed files no file of the map imports, in the given order. */
export interface GroupPack {
  directory: string;
  partPaths: string[];
  entryCandidates: string[];
}

/** One started scout. failure: null when the factory answered a scout in state done, else the reason as text. costDollars: scout.usage.cost of the answer, null when absent. report: the whole report of a scout in state done, else null. mayStillRun: the engine stopped waiting without having seen a final state. */
export interface ScoutRun {
  scoutId: string | null;
  failure: string | null;
  costDollars: number | null;
  report: string | null;
  mayStillRun: boolean;
}

/** written: the group's files no longer unexplored or stale; missed: those that still are; scoutRuns: first run, then the retry if one was made. */
export interface GroupOutcome {
  group: Group;
  written: string[];
  missed: string[];
  scoutRuns: ScoutRun[];
}

/** One pass of a run: writing the notes of files or the overviews of directories, checking both against the source, or a search for findings about the code (workflows, decoupling) and its judges. */
export type PassName = "notes" | "overviews" | "check" | "workflows" | "decoupling" | "judge";
