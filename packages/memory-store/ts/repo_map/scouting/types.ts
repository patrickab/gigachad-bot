/** Types of the measured files, their groups and packs, and the run of a scout. */

export interface SizedFile {
  /** Repository-relative POSIX path. */
  path: string;
  /** Repomix's token count. */
  tokens: number;
}

/** Every list is sorted by path (code unit). */
export interface Measurement {
  files: SizedFile[];
  /** Candidates Repomix left out. */
  skipped: string[];
  /** Files no scout can read whole. */
  tooLarge: SizedFile[];
}

export interface Group {
  /** 1-based, in run order. */
  index: number;
  /** Labels of its parts, in tree order. */
  parts: string[];
  /** In tree order. */
  files: SizedFile[];
  /** The sum of the files' tokens. */
  tokens: number;
}

export interface GroupPack {
  /** Absolute, outside the repository. */
  directory: string;
  /** Absolute, in reading order. */
  partPaths: string[];
  /** The packed files that no file of the map imports. */
  entryCandidates: string[];
}

export interface ScoutRun {
  /** null when no scout was started. */
  scoutId: string | null;
  /** null when the scout ended in state done. */
  failure: string | null;
  costDollars: number | null;
  /** Set only for a scout in state done. */
  report: string | null;
  /** Null when none was asked for, the factory is older or the scout failed. */
  answer: unknown;
  /** No final state was seen, so the scout may still be running. */
  mayStillRun: boolean;
}
