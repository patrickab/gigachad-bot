/** The lines the scouting passes word alike in a dry run's listing and in a run's report. */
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

/** `findingCount` leaves out findings that were already recorded. */
export function findingCountLine(findingCount: number): string {
  return `Findings added in this run: ${findingCount}`;
}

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

/** Empty when no run carried a cost. */
export function costLines(scoutRuns: readonly ScoutRun[]): string[] {
  const costs = scoutRuns.flatMap((run) => (run.costDollars === null ? [] : [run.costDollars]));
  if (costs.length === 0) return [];
  const totalDollars = costs.reduce((sum, cost) => sum + cost, 0);
  return [`Scout cost: $${totalDollars.toFixed(2)}`];
}
