/** The shapes shared by the parts of `repo-map populate`. */
import type { ExploringPassName } from "../explore/types.ts";
import type { Group, ScoutRun } from "../scouting/types.ts";

/** What the notes pass did with one group; `scoutRuns`: the first run, then the retry if one was made. */
export interface GroupOutcome {
  group: Group;
  written: string[];
  missed: string[];
  scoutRuns: ScoutRun[];
}

export type PassName = "notes" | "overviews" | "check" | ExploringPassName;
