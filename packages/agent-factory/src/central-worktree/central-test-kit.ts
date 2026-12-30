/**
 * Makes a central branch of any kind in a test's temporary repository, for rule cases that run against all three
 * (`kinds.test.ts`) and those of one rule value, and what forking, syncing, landing and a recorded gate proof need.
 * `makeTaskCheckout` and `commitOnMain` give the cases of a worktree's sync a repo with a coder's worktree.
 * - Each comes with its kind's real record and is read from it by the kind's own builder (`planCentral`, `waveCentral`,
 *   `workspaceCentral`), so a wrong builder fails the cases
 * - The wave is written into the wave store, not started: `waves.start` would run its runner beside the test
 * - Call it inside the tests of a file that set up `useCoreFixture()`, whose hooks remove everything made here
 */
import { expect } from "bun:test";
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { json, line, Log, record } from "memory-store";
import { loadTaskFiles } from "../base/config.ts";
import { runCommand } from "../base/run.ts";
import { registerRepo } from "../base/home.ts";
import { planCentral } from "../plan/plan-store.ts";
import { lookPiSlots } from "../pool/pi-slots.ts";
import { copyRepoTemplate, git } from "../base/base-test-kit.ts";
import { caseDir, startPlanStore } from "../task/core-test-kit.ts";
import { waveCentralBranchName } from "../wave/wave-declare.ts";
import { waveCentral } from "../wave/wave-record.ts";
import { appendWaveEvents, createWave, readWave } from "../wave/wave-store.ts";
import { commit, declaration } from "../wave/wave-test-kit.ts";
import { openWorkspace, workspaceCentral } from "../workspace/workspaces.ts";
import type { GateStep } from "../answers.ts";
import { INFRA_EXIT } from "../task/state.ts";
import { proofsDir, RULES, type CentralBranch, type CentralKind } from "./central.ts";
import { forkCentral, type CentralFork } from "./fork.ts";
import type { CentralLanding } from "./land.ts";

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

/** A plan forks from the branch checked out in `repo`, so `target` is checked out meanwhile, also when a worktree has it. */
async function makePlan(repo: string, target: string): Promise<CentralBranch> {
  const checkedOut = git(repo, "branch", "--show-current");
  git(repo, "checkout", "--quiet", "--ignore-other-worktrees", target);
  try {
    return planCentral(await startPlanStore(repo));
  } finally {
    git(repo, "checkout", "--quiet", checkedOut);
  }
}

/** A new wave of `plan` on its branch. A sync run finds a plan only through the waves that name it. */
export const makeWaveOfPlan = (plan: CentralBranch): Promise<CentralBranch> => makeWave(plan.repo, plan.branch, plan.id);

async function makeWave(repo: string, target: string, plan: string | null = null): Promise<CentralBranch> {
  const id = crypto.randomUUID();
  const tag = `factory/${id.slice(0, 8)}`;
  const branch = waveCentralBranchName(target, tag);
  const base = git(repo, "rev-parse", target);
  git(repo, "branch", branch, base);
  await createWave(declaration(id, { repo, tag, plan, branch, target, base, origin: null }));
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

// ---- fork and clean-up ----

/** The branch of the forks made by hand (`forkOf`); one of `makeCentral` has a name of its own. */
export const FORK_BRANCH = "collected";

export const forkOf = (kind: CentralKind, repo: string, base: string | null = "refs/heads/main"): CentralFork => ({
  kind,
  id: `${kind}-1`,
  repo,
  branch: FORK_BRANCH,
  target: "main",
  base,
  rules: RULES[kind],
});

/** Makes `fork` with a record step that succeeds; answers the branch the step was given. */
export const recordedFork = (fork: CentralFork): Promise<CentralBranch> => forkCentral(fork, async (central) => central);

export const branchExists = (repo: string, branch = FORK_BRANCH): boolean => git(repo, "branch", "--list", branch) !== "";
export const isCheckedOut = (repo: string, branch = FORK_BRANCH): boolean => git(repo, "worktree", "list", "--porcelain").includes(`branch refs/heads/${branch}`);
export const heldSlots = async (): Promise<number> => (await lookPiSlots()).slots.filter(({ owner }) => owner !== null).length;

export async function expectNothingLeft(repo: string, branch = FORK_BRANCH): Promise<void> {
  expect(branchExists(repo, branch)).toBe(false);
  expect(isCheckedOut(repo, branch)).toBe(false);
  expect(await heldSlots()).toBe(0);
}

// ---- gate proofs ----

/** How a recorded proof ended: passed, failed by its gate or by its environment, or not at all (its runner is dead). */
export type RecordedProofEnd = "passed" | "gate" | "environment" | "interrupted";

const GATE_EXIT = { passed: 0, gate: 1, environment: INFRA_EXIT };

/** Records a proof of `commitId` that ended as `end`, without running one; its id. */
export async function recordProof(repo: string, commitId: string, end: RecordedProofEnd): Promise<string> {
  const id = crypto.randomUUID();
  const fields = { repo: line(), branch: line(), commit: line(), origin: line(), dependencies: json({ nullable: true }) };
  const log = new Log(record("proof", { describe: "a proof", fields }), join(proofsDir(), `${id}.jsonl`), {});
  await log.add({ repo, branch: "main", commit: commitId, origin: "", dependencies: null }, "factory");
  if (end === "interrupted") return id;
  const step: GateStep = { argv: ["recorded-gate"], exitCode: GATE_EXIT[end], killed: false, durationMs: 1, outputTail: "" };
  const failure = end === "passed" ? { state: "passed" } : { state: "failing", step: "recorded-gate", tail: "recorded failure", log: "recorded.log" };
  await log.event({ ...failure, steps: [step] }, "factory");
  return id;
}

// ---- sync ----

/** Records that a wave's merge produced `commitId`: a target's gate is green on it without a proof. */
export async function recordAsWaveMerge(repo: string, commitId: string): Promise<void> {
  const id = crypto.randomUUID();
  await createWave(declaration(id, { repo, plan: null, tag: `factory/green-${id.slice(0, 8)}`, origin: null }));
  await appendWaveEvents(id, [
    { at: new Date().toISOString(), kind: "merge", from: "base", to: commitId },
    { at: new Date().toISOString(), kind: "stage", stage: "merged", reason: null },
  ]);
}

// ---- a checkout someone works in ----

export const CHECKOUT_TASK = { branch: "task", mainBranch: "main" };

/** A repo on `main` holding `README.md` and `other.txt`, and a worktree on `CHECKOUT_TASK`'s branch off it. */
export function makeTaskCheckout(): { repo: string; worktree: string } {
  const [repo, worktree] = [join(caseDir, "repo"), join(caseDir, "worktree")];
  copyRepoTemplate(repo, "task checkout", (template) => {
    writeFileSync(join(template, "README.md"), "readme\n");
    commit(template, "other.txt", "other\n", "base");
  });
  git(repo, "worktree", "add", "--quiet", "-b", CHECKOUT_TASK.branch, worktree, CHECKOUT_TASK.mainBranch);
  return { repo, worktree };
}

/** Commits `file` onto the `main` checked out in `repo` and answers the commit. */
export const commitOnMain = (repo: string, file: string, text: string): string => commit(repo, file, text, `main edit of ${file}`);

// ---- landing ----

/** A central branch forked from `target` with two commits: `b.txt` and `c.txt`. */
export async function makeCentralWithWork(kind: CentralKind, repo: string, target = "main"): Promise<CentralBranch> {
  return commitWork(await makeCentral(kind, repo, target));
}

/** A wave of the new plan `plan` with the two commits of `makeCentralWithWork`. */
export const makeWaveOfPlanWithWork = async (plan: CentralBranch): Promise<CentralBranch> => commitWork(await makeWaveOfPlan(plan));

function commitWork(central: CentralBranch): CentralBranch {
  commitOnCentral(central, "b.txt", "b\n");
  commitOnCentral(central, "c.txt", "c\n");
  return central;
}

/** The folder a landing runs in: a wave, which has no central worktree, is checked out for it. */
function landingFolder({ repo, branch, worktree }: CentralBranch): string {
  if (worktree !== null) return worktree;
  const folder = join(dirname(repo), "landing");
  git(repo, "worktree", "add", "-q", folder, branch);
  return folder;
}

/** What a kind would supply to land `central` as `feat: landed`, under the factory.yaml of its target. */
export async function landingOf(central: CentralBranch): Promise<CentralLanding> {
  const { repo, target } = central;
  const base = git(repo, "rev-parse", target);
  const { config } = await loadTaskFiles(runCommand, repo, base);
  return {
    root: landingFolder(central),
    base,
    config,
    recordAs: { kind: "landing", wave: null, plan: null, task: null },
    message: { title: "feat: landed", body: "" },
    clean: { message: { title: "feat: landed", body: "" }, goals: [] },
  };
}
