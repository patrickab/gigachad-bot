/**
 * Makes a central branch of any kind in a test's temporary repository, for rule cases that run against all three.
 * - Each comes with its kind's real record and is read from it by the kind's own builder (`planCentral`, `waveCentral`,
 *   `workspaceCentral`), so a wrong builder fails the cases
 * - The wave is written into the wave store, not started: `waves.start` would run its runner beside the test
 * - Call it inside the tests of a file that set up `useCoreFixture()`, whose hooks remove everything made here
 */
import { dirname, join } from "node:path";
import { registerRepo } from "../base/settings.ts";
import { planCentral } from "../plan/plan-store.ts";
import { git, startPlanStore } from "../task/core-test-kit.ts";
import { waveCentralBranchName } from "../wave/wave-declare.ts";
import { waveCentral } from "../wave/wave-record.ts";
import { createWave, readWave } from "../wave/wave-store.ts";
import { commit, declaration } from "../wave/wave-test-kit.ts";
import { openWorkspace, workspaceCentral } from "../workspace/workspaces.ts";
import type { CentralBranch, CentralKind } from "./central.ts";

export const KINDS: readonly CentralKind[] = ["plan", "wave", "chat"];

/** A new central branch at the tip of `target`, a branch of `repo` with a `factory.yaml`; its record is open. */
export async function makeCentral(kind: CentralKind, repo: string, target = "main"): Promise<CentralBranch> {
  switch (kind) {
    case "plan":
      return makePlan(repo, target);
    case "wave":
      return makeWave(repo, target);
    case "chat":
      await registerRepo(repo);
      return workspaceCentral(await openWorkspace({ repo, title: "work", target }));
  }
}

/** A plan forks from the branch checked out in `repo`, so `target` is checked out meanwhile. */
async function makePlan(repo: string, target: string): Promise<CentralBranch> {
  const checkedOut = git(repo, "branch", "--show-current");
  git(repo, "checkout", "--quiet", target);
  try {
    return planCentral(await startPlanStore(repo));
  } finally {
    git(repo, "checkout", "--quiet", checkedOut);
  }
}

async function makeWave(repo: string, target: string): Promise<CentralBranch> {
  const id = crypto.randomUUID();
  const tag = `factory/${id.slice(0, 8)}`;
  const branch = waveCentralBranchName(target, tag);
  const base = git(repo, "rev-parse", target);
  git(repo, "branch", branch, base);
  await createWave(declaration(id, { repo, tag, plan: null, branch, target, base, origin: null }));
  return waveCentral((await readWave(id)).fold);
}

/** Commits `file` onto the central branch and answers the commit; one without a central worktree is checked out for it only. */
export function commitOnCentral({ repo, branch, worktree }: CentralBranch, file: string, text: string): string {
  const message = `feat: ${file}`;
  if (worktree !== null) return commit(worktree, file, text, message);
  const checkout = join(dirname(repo), "central-commit");
  git(repo, "worktree", "add", "--quiet", checkout, branch);
  try {
    return commit(checkout, file, text, message);
  } finally {
    git(repo, "worktree", "remove", "--force", checkout);
  }
}
