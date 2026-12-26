/**
 * `bun explainer-runner.ts <explainer dir>`: the detached job of one repository's explainer (`explainers.ts` starts it
 * holding its lock): runs the queue (`explainer-queue.ts`) until it has nothing left to do.
 * - A wake finds the lock held until the very end and starts nothing. So the runner gives the lock up itself and wakes
 *   once more: what came in after the queue's last look starts the next job
 * - After an error it does not: the next wake tries again, else a lasting fault would start jobs without end
 */
import { repoStoreName } from "memory-store/repo-map";
import { runJob } from "../base/job.ts";
import { unlockFile } from "../base/lock.ts";
import { runExplainerQueue } from "./explainer-queue.ts";
import { explainerJob, readCheckout, scoutExplainer, wakeExplainers } from "./explainers.ts";

if (import.meta.main) {
  const dir = process.argv[2]!;
  await runJob(explainerJob, dir, async () => {
    const repo = await readCheckout(dir);
    const clock = { now: Date.now, sleep: Bun.sleep };
    await runExplainerQueue({ repository: await repoStoreName(repo), dir, agent: scoutExplainer(repo), clock });
    await unlockFile(explainerJob.files(dir).lock);
    await wakeExplainers(repo);
  });
}
