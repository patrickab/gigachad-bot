/**
 * `bun upstream-runner.ts <repo> <branch>`: brings what other hosts landed into the local branch (`upstream.ts`) and tells
 * its dependents, for a host that catches up (`redeploy.sh catch-up`). Prints the branch's commit, or exits 1 with the problem.
 */
import { loadTaskFiles } from "../base/config.ts";
import { closeEngine } from "../base/engine.ts";
import { runCommand } from "../base/run.ts";
import { errorText } from "../base/util.ts";
import { targetMoved } from "../central-worktree/central.ts";
import { bringUpstreamIn, gatesOnMerge } from "./upstream.ts";

const [repo = "", branch = ""] = process.argv.slice(2);
try {
  const { config } = await loadTaskFiles(runCommand, repo, `refs/heads/${branch}`);
  const { tip, isMoved, problem } = await bringUpstreamIn(repo, branch, config, gatesOnMerge(repo, config));
  if (isMoved) await targetMoved(repo, branch);
  if (problem !== null) throw new Error(problem);
  console.log(tip);
  await closeEngine();
} catch (error) {
  console.error(errorText(error));
  process.exit(1);
}
