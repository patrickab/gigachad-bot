/**
 * Shapes shared by the populate modules (types only, no behaviour).
 *
 * - Consumes the group and the scout run of ../scouting/types.ts and the names of the exploring passes (../explore/types.ts)
 * - Provides the outcome of a notes group and the names of the passes to fan-out, populate, report and ../cli/populate.ts
 */
import type { ExploringPassName } from "../explore/types.ts";
import type { Group, ScoutRun } from "../scouting/types.ts";

/** written: the group's files no longer unexplored or stale; missed: those that still are; scoutRuns: first run, then the retry if one was made. */
export interface GroupOutcome {
  group: Group;
  written: string[];
  missed: string[];
  scoutRuns: ScoutRun[];
}

/** One pass of a run: writing the notes of files or the overviews of directories, checking both against the source, or an exploring pass. */
export type PassName = "notes" | "overviews" | "check" | ExploringPassName;
