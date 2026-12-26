/**
 * Scouts without a run, for tests of what others make of a scout's record: a real one starts a runner and a Pi
 * thread, 2 s of CPU. `scout-runner.test.ts` and the tests that do not call this kit run real ones.
 *
 * - `startIdleScouts()`: every scout this process starts from then on gets a runner that holds its lock and does nothing,
 *   its record stays `queued` until the test records a state. Answers the undo; the runner dies with its scout's
 *   cancel or with the test's home
 * - `reportScout()`: what a runner leaves behind for a done scout
 */
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { until } from "../base/base-test-kit.ts";
import { scratch } from "../task/core-test-kit.ts";
import { readScout, recordScoutState, SCOUT_RUNNER_PATH, scoutJob } from "./scouts.ts";

export function startIdleScouts(): () => void {
  const idleRunner = join(scratch, "idle-scout-runner.ts");
  writeFileSync(idleRunner, "setInterval(() => {}, 60_000);\n");
  scoutJob.runner = idleRunner;
  return () => {
    scoutJob.runner = SCOUT_RUNNER_PATH;
  };
}

/** Ends the scout in `dir` as done with `report`, once its starter has written its record. */
export async function reportScout(dir: string, report: string): Promise<void> {
  await until(() => readScout(dir).then(() => true, () => false));
  writeFileSync(join(dir, "report.md"), report);
  await recordScoutState(dir, "done");
}
