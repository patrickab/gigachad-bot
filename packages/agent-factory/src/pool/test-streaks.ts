/**
 * Which tests a task is stuck on (contract test-runs): run again and again, slowly, without a pass.
 * - Pure: all of it is derived from the recorded command facts, there is no second record
 * - A pass and a failed run that was not slow end a streak; a report is due at every `STUCK_RUNS`th run of one
 */
import type { CommandFact } from "../answers.ts";

export const STUCK_RUNS = 3;
export const SLOW_RUN_MS = 60_000;

/** A test one task runs again and again without a pass. */
export type StuckTest = { task: string; test: string; runs: number; spentMs: number; at: string };

type Streak = { runs: number; spentMs: number; reported: StuckTest | null };

/** The open streaks of `commands` (any tasks, any order) that reached a report, one per task and test. */
export function stuckTests(commands: readonly CommandFact[]): StuckTest[] {
  const streaks = new Map<string, Streak>();
  const byEnd = [...commands].sort((a, b) => a.endedAt.localeCompare(b.endedAt));
  for (const { task, tests, startedAt, endedAt } of byEnd) {
    if (task === null || tests === undefined) continue;
    const durationMs = Date.parse(endedAt) - Date.parse(startedAt);
    for (const { name, outcome } of tests) {
      const key = JSON.stringify([task, name]);
      const isSlowFailure = outcome === "failed" && durationMs > SLOW_RUN_MS;
      if (!isSlowFailure) {
        streaks.delete(key);
        continue;
      }
      const streak = streaks.get(key) ?? { runs: 0, spentMs: 0, reported: null };
      streak.runs += 1;
      streak.spentMs += durationMs;
      if (streak.runs % STUCK_RUNS === 0) streak.reported = { task, test: name, runs: streak.runs, spentMs: streak.spentMs, at: endedAt };
      streaks.set(key, streak);
    }
  }
  return [...streaks.values()].flatMap((streak) => streak.reported ?? []);
}

/** The key of one report of a streak; the next report of the same streak has another. */
export function stuckTestKey(stuck: StuckTest): string {
  // `at` keeps a later streak of the same test apart from this one.
  return JSON.stringify([stuck.task, stuck.test, stuck.runs, stuck.at]);
}
