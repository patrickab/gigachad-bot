/**
 * `bun upstream-runner.ts <repo> <branch>`: brings what other hosts landed into the local branch (`upstream.ts`) and tells
 * its dependents, for a host that catches up (`redeploy.sh catch-up`). Prints the branch's commit, or exits 1 with the problem.
 */
import { loadTaskFiles } from "../base/config.ts";
import { closeEngine } from "../base/engine.ts";
import { runCommand } from "../base/run.ts";
import { errorText } from "../base/util.ts";
import { targetMoved } from "../central-worktree/central.ts";
import { workspaceLandingGates } from "./gates.ts";
import { bringUpstreamIn, gatesOnMerge } from "./upstream.ts";

const [repo = "", branch = ""] = process.argv.slice(2);
try {
  const { config } = await loadTaskFiles(runCommand, repo, `refs/heads/${branch}`);
  // Nothing is pushed here: a later push checks the merge with the gates of its own landing and of each refused one in it.
  const check = gatesOnMerge(repo, config, { kind: "change", list: workspaceLandingGates(config), ownTests: false, roundGates: [] });
  const { tip, isMoved, problem } = await bringUpstreamIn(repo, branch, config, check);
  if (isMoved) await targetMoved(repo, branch);
  if (problem !== null) throw new Error(problem);
  console.log(tip);
  await closeEngine();
} catch (error) {
  console.error(errorText(error));
  process.exit(1);
}
