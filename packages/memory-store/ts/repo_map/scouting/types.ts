/**
 * Shapes the scouting modules and their callers pass around (types only, no behaviour).
 *
 * - Consumes nothing
 * - Provides measured files, their groups and packs, and the run of one scout to scouting, populate, checks and explore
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

/** One started scout. failure: null when the factory answered a scout in state done, else the reason as text. costDollars: scout.usage.cost of the answer, null when absent. report: the whole report of a scout in state done, else null. answer: its typed answer, null when none was asked for, the factory is older or the scout failed. mayStillRun: the engine stopped waiting without having seen a final state. */
export interface ScoutRun {
  scoutId: string | null;
  failure: string | null;
  costDollars: number | null;
  report: string | null;
  answer: unknown;
  mayStillRun: boolean;
}
