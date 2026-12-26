/**
 * The lines every scouting pass words alike in the listing of a dry run and in the report of a run (pure).
 *
 * - Consumes the run of one scout (./types.ts)
 * - Provides them to the exploring passes (../explore/) and to ../populate/report.ts
 * - A scout counts as started when the factory answered it with an id; a cost line appears only when at least one
 *   answer of the pass carried a cost
 */
import type { ScoutRun } from "./types.ts";

export function onOneLine(text: string): string {
  return text.trim().replace(/\s+/g, " ");
}

export function pathListLines(title: string, paths: readonly string[]): string[] {
  if (paths.length === 0) return [`${title}: none`];
  return [`${title}:`, ...paths.map((path) => `  - ${path}`)];
}

export function plannedGroupLines(groups: readonly (readonly string[])[]): string[] {
  if (groups.length === 0) return ["Groups: none"];
  return ["Groups:", ...groups.map((names, index) => `  ${index + 1}. ${names.join(", ")}`)];
}

export function leftOverText({ name, reason }: { name: string; reason: string }): string {
  return `${onOneLine(name)}: ${onOneLine(reason)}`;
}

/** Without those an earlier run or an earlier load of the same report had added. */
export function findingCountLine(findingCount: number): string {
  return `Findings added in this run: ${findingCount}`;
}

/** Scouts, wall time and cost of a pass that also collects the scouts an aborted run left open. */
export function effortLines(passLabel: string, scoutRuns: readonly ScoutRun[], wallTimeSeconds: number): string[] {
  return [
    `Scouts started or collected from an earlier run: ${startedScoutCount(scoutRuns)}`,
    `Wall time of the ${passLabel}: ${wallTimeSeconds.toFixed(1)} s`,
    ...costLines(scoutRuns),
  ];
}

export function startedScoutCount(scoutRuns: readonly ScoutRun[]): number {
  return scoutRuns.filter((run) => run.scoutId !== null).length;
}

export function scoutFailureLines(scoutRuns: readonly ScoutRun[]): string[] {
  return scoutRuns.flatMap((run) => (run.failure === null ? [] : [`  scout failure: ${run.failure}`]));
}

export function costLines(scoutRuns: readonly ScoutRun[]): string[] {
  const costs = scoutRuns.flatMap((run) => (run.costDollars === null ? [] : [run.costDollars]));
  if (costs.length === 0) return [];
  const totalDollars = costs.reduce((sum, cost) => sum + cost, 0);
  return [`Scout cost: $${totalDollars.toFixed(2)}`];
}
