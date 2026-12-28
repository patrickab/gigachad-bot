/**
 * `bun workspace-land-runner.ts <workspace id>`: the detached runner of one workspace's land job (`landJob`).
 * `startLand` and a read that resumes the landing spawn it holding the job's lock. It outlives the landing: once `landWorkspace` wrote
 * `landed` it follows the full run to its end (`landWithFullRun`), then `runJob` gives the lock up.
 */
import { runJob } from "../base/job.ts";
import { landWithFullRun } from "./workspace-full-run.ts";
import { landJob, landWorkspace } from "./workspace-land.ts";

if (import.meta.main) {
  const [id] = process.argv.slice(2) as [string];
  await runJob(landJob, id, () => landWithFullRun(id, () => landWorkspace(id, process.env), process.env));
}
