/**
 * The gate proof of a central branch or a target: `merge_gates` of the branch's `factory.yaml` run on its tip in a
 * worktree of its own, in the background, so it is known whether the branch holds before work builds on it.
 * - The record `proofs/<id>.jsonl` is a `Log`: an `add` of the declaration, then one `end` event with the `GateStep`s
 *   (`ProofView.steps` maps them to `ProofStep`). Its lifecycle is a detached job (`proofKind`, `src/base/job.ts`): without
 *   an `end` it is `running` while its runner holds `<id>.runner.lock`, else `interrupted`
 * - No `FACTORY_BASE` nor `FACTORY_CHANGED`: `merge_gates` run in full (contract task-gate-env). One rerun per step:
 *   passing then, the proof is `flaky`
 * - A failing end is a gate's or the environment's (`failureCause`), read from the stored steps: proofs of older
 *   releases tell it too
 * - The worktree is removed (forced: gate output is scratch) before the `end` is written
 * - Its process entry is `wave/gates-prove-runner.ts`, started by path: it wakes whom the end concerns
 * - A commit the factory's own landing produced is green without a proof. The records that tell lie in higher areas, so
 *   the caller hands that knowledge in (`LandedCommits`); without it such a commit is proven like any other
 * - A commit whose latest ended proof a gate failed is known red: `proveCentral` answers that proof instead of a new one,
 *   unless its caller asks to prove it again (`ProofOptions.provesRedAgain`). `gates.prove` always proves anew
 * - The target gate (contract target-sync): whether a target's commit may be merged into the branches below it. A
 *   commit whose proof failed stays failing there and is never proven again
 * - A proof of a plan's central branch records the plan's cross-repository dependencies with its declaration and links
 *   them into its worktree before the gates (contract dependency-checkouts); a proof without them links none
 */
import { existsSync } from "node:fs";
import { mkdir, readdir, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { loadTaskFiles, runAfterCreate } from "../base/config.ts";
import { trackGates, type GateTracker } from "../task/gate-progress.ts";
import { gateStepPassed, runGates } from "../task/gates.ts";
import type { GateStep } from "../answers.ts";
import { git, removeWorktree, worktreePath } from "../base/git.ts";
import { linkDependencies } from "../base/dependency-checkouts.ts";
import type { SlotDependencies } from "../pool/pi-slots-folder.ts";
import { CommandRunner, runCommand, type CommandResult, type Exec } from "../base/run.ts";
import { withLock } from "../base/lock.ts";
import { factoryHome, repoDirName } from "../base/home.ts";
import { jobsOf, readJob, startJob, type Job, type JobKind } from "../base/job.ts";
import { json, line, Log, record } from "memory-store";
import type { RunnerEnv } from "../base/spawn.ts";
import { requireTarget } from "../task/launch.ts";
import { INFRA_EXIT } from "../task/state.ts";
import { byId, errorText, FactoryError, ifMissing, outputTail } from "../base/util.ts";

export type ProofState = "running" | "passed" | "flaky" | "failing";

export interface ProofDeclaration {
  id: string;
  repo: string;
  branch: string;
  /** The tip the proof runs on. */
  commit: string;
  /** The declaring Pi session, null from the CLI. */
  origin: string | null;
  createdAt: string;
}

/** `environment`: the worktree, a hook, or a gate that ended with `INFRA_EXIT`; the proof says nothing about the commit. */
export type FailureCause = "gate" | "environment";

export interface ProofStep {
  command: string;
  passed: boolean;
  wallMs: number;
  /** The failing test names of a step that passed on its rerun. */
  flaky: string[];
}

export interface ProofView extends ProofDeclaration {
  state: ProofState;
  steps: ProofStep[];
  flaky: string[];
  /** The failing step (`hooks.after_create ...` for a hook), what failed, its output's tail and the path of its full output. */
  failing: { step: string; cause: FailureCause; tail: string; log: string } | null;
  endedAt: string | null;
  running: boolean;
  /** `running` in its record, no runner lives: it never ends. */
  interrupted: boolean;
}

/** Which commits the factory's own landings produced, read from records of higher areas. */
export interface LandedCommits {
  /** A wave's merge produced it: it needs no proof, but one that failed counts. */
  isWaveMerge(repo: string, commit: string): Promise<boolean>;
  /** A plan landed it: green whatever its proofs say. */
  isPlanLanding(repo: string, commit: string): Promise<boolean>;
}

/** A lookup of `LandedCommits` left out: such a commit is proven like any other. */
export interface ProofOptions extends Partial<LandedCommits> {
  /** Linked into the proof's worktree; none by default. */
  dependencies?: SlotDependencies | null;
  /** The id of a new proof, for a caller that names it before it starts. */
  id?: string;
  /** A commit a gate failed on is proven again, for a request of a person or a run that judges on its own; by default its red proof is answered. */
  provesRedAgain?: boolean;
}

type End = { state: Exclude<ProofState, "running">; at: string; steps: GateStep[]; step?: string; tail?: string; log?: string };

export function proofsDir(): string {
  return join(factoryHome(), "proofs");
}

const proofPath = (id: string) => join(proofsDir(), `${id}.jsonl`);
export const failingLogPath = (id: string) => join(proofsDir(), `${id}.failing.log`);

const proof = record("proof", {
  describe: "a gate proof of a branch tip",
  fields: { repo: line({ required: true }), branch: line({ required: true }), commit: line({ required: true }), origin: line(), dependencies: json<SlotDependencies>({ nullable: true }) },
});
const proofLog = (id: string) => new Log(proof, proofPath(id), {});

/** The record of proof `id`: its declaration and its end, if any. Throws `not_found`. */
async function readProof(id: string): Promise<ProofRecord> {
  if (!existsSync(proofPath(id))) throw new FactoryError("not_found", `no proof has the id "${id}"`);
  const actions = await proofLog(id).since(0);
  const added = actions.find((action) => action.op === "add");
  if (added === undefined) throw new FactoryError("not_found", `no proof has the id "${id}"`);
  const { repo, branch, commit, origin, dependencies } = added.data as { repo: string; branch: string; commit: string; origin: string; dependencies?: SlotDependencies | null };
  const declaration: ProofDeclaration = { id, repo, branch, commit, origin: origin === "" ? null : origin, createdAt: added.at };
  const ended = actions.find((action) => action.op === "event");
  // A proof recorded before proofs named their dependencies has none.
  return { declaration, dependencies: dependencies ?? null, end: ended === undefined ? undefined : ({ ...ended.data, at: ended.at } as End) };
}

async function proofIds(): Promise<string[]> {
  const names = await ifMissing(readdir(proofsDir()), []);
  return names.filter((name) => name.endsWith(".jsonl")).map((name) => name.slice(0, -".jsonl".length));
}

/** What `runProof` answers of the proof it ended. */
export type EndedProof = Pick<ProofDeclaration, "id" | "repo" | "branch"> & { state: End["state"] };

type ProofRecord = { declaration: ProofDeclaration; dependencies: SlotDependencies | null; end: End | undefined };

/** A proof as a detached job. */
export const proofKind: JobKind<ProofRecord> = {
  name: "proof",
  runner: join(import.meta.dirname, "..", "wave", "gates-prove-runner.ts"),
  files: (id) => ({ lock: join(proofsDir(), `${id}.runner.lock`), log: join(proofsDir(), `${id}.log`) }),
  ids: proofIds,
  read: readProof,
  ended: (record) => record.end !== undefined,
  origin: (record) => record.declaration.origin,
};

export async function proofView(id: string): Promise<ProofView> {
  return viewOfJob(await readJob(proofKind, id));
}

function viewOfJob({ record, state }: Job<ProofRecord>): ProofView {
  const { declaration, end } = record;
  const steps = (end?.steps ?? []).map(proofStep);
  return {
    ...declaration,
    state: end?.state ?? "running",
    steps,
    flaky: [...new Set(steps.flatMap((step) => step.flaky))],
    failing: end?.state === "failing" ? { step: end.step ?? "", cause: failureCause(end.steps), tail: end.tail ?? "", log: end.log ?? "" } : null,
    endedAt: end?.at ?? null,
    running: state === "running",
    interrupted: state === "interrupted",
  };
}

/** Why a proof with these `steps` failed: the gates stop at the first failing one, and none failed when the proof broke around them. */
function failureCause(steps: readonly GateStep[]): FailureCause {
  const last = steps.at(-1);
  const isGateFailure = last !== undefined && !gateStepPassed(last) && (last.killed || last.exitCode !== INFRA_EXIT);
  return isGateFailure ? "gate" : "environment";
}

/** A stored gate step as the proof's view shows it. */
function proofStep(step: GateStep): ProofStep {
  return { command: step.argv.join(" "), passed: gateStepPassed(step), wallMs: step.durationMs, flaky: step.flaky ?? [] };
}

/** The proof whose id is `id` or starts with it. */
export async function findProof(id: string): Promise<string> {
  return byId(await proofIds(), (proof) => proof, id, "proof");
}

/** It ends no more by itself: ended, or interrupted. */
export function proofRests(view: ProofView): boolean {
  return view.state !== "running" || view.interrupted;
}

/** It waits for the supervisor: `failing` or interrupted. */
export function proofNeedsAttention(view: ProofView): boolean {
  return view.state === "failing" || view.interrupted;
}

/** The views of the proofs Pi session `origin` declared. */
export async function proofsOf(origin: string): Promise<ProofView[]> {
  return (await jobsOf(proofKind, origin)).map(viewOfJob);
}

const proofWorktree = (declaration: ProofDeclaration) => worktreePath(declaration.repo, `proof-${declaration.id.slice(0, 8)}`);

/** Removes the worktrees the interrupted proofs of `repo` left. */
async function removeLeftovers(repo: string): Promise<void> {
  for (const id of await proofIds()) {
    const view = await proofView(id).catch(() => undefined);
    if (view?.repo !== repo || !view.interrupted || !existsSync(proofWorktree(view))) continue;
    await removeWorktree(runCommand, repo, proofWorktree(view)).catch((error: unknown) => log(id, `the leftover worktree stays: ${errorText(error)}`));
  }
}

/** Starts a proof of `branch`'s tip `commit` in `repo`, whatever proofs of it exist; answers its id. */
async function startProof(repo: string, branch: string, commit: string, origin: string | null, env: RunnerEnv, { dependencies = null, id = crypto.randomUUID() }: ProofOptions = {}): Promise<string> {
  await removeLeftovers(repo);
  let isDeclared = false;
  const declare = async () => {
    await proofLog(id).add({ repo, branch, commit, origin: origin ?? "", dependencies }, "factory");
    isDeclared = true;
  };
  const discard = () => rm(proofPath(id), { force: true });
  await startJob(proofKind, id, { env, cwd: import.meta.dirname, declare, discard }).catch((error: unknown) => {
    // Only a runner that did not start is this answer's error; a failed declaration is rethrown as it is.
    if (!isDeclared) throw error;
    throw new FactoryError("failed", `the runner of proof ${id.slice(0, 8)} did not start (${errorText(error)})`);
  });
  return id;
}

/** `gates.prove`: a new proof of `branch`'s tip in `repo` started, whatever proofs of it exist; answers its view. */
export async function proveBranch(repo: string, branch: string, origin: string | null, env: RunnerEnv): Promise<ProofView> {
  await requireTarget(repo, branch);
  const commit = await git(runCommand, repo, ["rev-parse", "--verify", `refs/heads/${branch}^{commit}`]);
  return proofView(await startProof(repo, branch, commit, origin, env));
}

/**
 * The id of the proof of `branch`'s tip `commit`; null when it is green without one (`needsProof`).
 * - A passed, flaky or running proof of the commit is reused, else a red one a gate failed (not with `provesRedAgain`),
 *   else a new one starts, its end told to session `origin`. So the proof answered may be `failing`
 * - One lock per commit, so callers at the same moment share the proof
 */
export async function proveCentral(repo: string, branch: string, commit: string, origin: string | null, env: RunnerEnv, options: ProofOptions = {}): Promise<string | null> {
  if (!(await needsProof(repo, commit, options))) return null;
  await mkdir(proofsDir(), { recursive: true });
  const lock = join(proofsDir(), `${repoDirName(repo)}.${commit}.start.lock`);
  return withLock(lock, `a proof of ${commit} is starting`, Infinity, async () => {
    const usable = await usableProof(repo, commit);
    if (usable !== null) return usable;
    const red = options.provesRedAgain ? undefined : await gateRedProof(repo, commit);
    return red?.id ?? startProof(repo, branch, commit, origin, env, options);
  });
}

/**
 * Whether only a proof tells that `commit` is green: it has `merge_gates` and, by the lookups handed, no plan's landing
 * produced it, nor a wave's merge that no gate failed on since.
 */
async function needsProof(repo: string, commit: string, { isWaveMerge, isPlanLanding }: Partial<LandedCommits>): Promise<boolean> {
  const { config } = await loadTaskFiles(runCommand, repo, commit);
  if (config.merge_gates.length === 0) return false;
  if (await isPlanLanding?.(repo, commit)) return false;
  const isGreenByMerge = (await isWaveMerge?.(repo, commit)) && (await gateRedProof(repo, commit)) === undefined;
  return !isGreenByMerge;
}

/** A passed, flaky or running proof of `commit`; null when there is none. */
async function usableProof(repo: string, commit: string): Promise<string | null> {
  for (const id of await proofIds()) {
    const view = await proofView(id).catch(() => undefined);
    if (view?.repo === repo && view.commit === commit && view.state !== "failing" && !view.interrupted) return id;
  }
  return null;
}

export async function proofsOfCommit(repo: string, commit: string): Promise<ProofView[]> {
  const views = await Promise.all((await proofIds()).map((id) => proofView(id).catch(() => undefined)));
  return views.filter((view): view is ProofView => view?.repo === repo && view.commit === commit);
}

function latestFailing(proofs: ProofView[]): ProofView | undefined {
  const failing = proofs.filter((view) => view.state === "failing");
  return failing.sort((first, second) => first.createdAt.localeCompare(second.createdAt)).at(-1);
}

/** The latest failing proof of `commit` in `repo`, if one ended. */
export async function failingProof(repo: string, commit: string): Promise<ProofView | undefined> {
  return latestFailing(await proofsOfCommit(repo, commit));
}

/** The latest failing proof of `commit` in `repo` while no proof of it passed or runs. */
export async function redProof(repo: string, commit: string): Promise<ProofView | undefined> {
  const proofs = await proofsOfCommit(repo, commit);
  const isGreenOrRunning = proofs.some((view) => view.state !== "failing" && !view.interrupted);
  return isGreenOrRunning ? undefined : latestFailing(proofs);
}

/** The `redProof` of `commit` when a gate failed it; a failure of the environment says nothing about the commit. */
async function gateRedProof(repo: string, commit: string): Promise<ProofView | undefined> {
  const red = await redProof(repo, commit);
  return red?.failing?.cause === "gate" ? red : undefined;
}

// ---- the target gate ----

export type TargetGate = { state: "green" } | { state: "pending"; proof: string } | { state: "failing"; proof: string; step: string };

const GREEN: TargetGate = { state: "green" };

/**
 * Whether `commit` of `target` may be merged into the branches below it. One that no landing produced is proven
 * (`proveCentral`) with `fallbackOrigin` told of its end: every commit the factory authored is green already, so the
 * author of an unproven commit is outside it.
 */
export async function targetGate(repo: string, target: string, commit: string, fallbackOrigin: string | null, env: RunnerEnv, landed: Partial<LandedCommits> = {}): Promise<TargetGate> {
  const recorded = await recordedTargetGate(repo, commit, landed);
  if (recorded !== null) return recorded;
  const proofId = await proveCentral(repo, target, commit, fallbackOrigin, env, { isWaveMerge: landed.isWaveMerge });
  return proofId === null ? GREEN : gateOfProof(proofId);
}

/** `targetGate` from what is recorded, starting nothing; null when only a new proof can tell. */
export async function recordedTargetGate(repo: string, commit: string, landed: Partial<LandedCommits> = {}): Promise<TargetGate | null> {
  if (await landed.isPlanLanding?.(repo, commit)) return GREEN;
  const red = await redProof(repo, commit);
  if (red !== undefined) return { state: "failing", proof: red.id, step: red.failing?.step ?? "" };
  // A plan's landing answered above.
  if (!(await needsProof(repo, commit, { isWaveMerge: landed.isWaveMerge }))) return GREEN;
  const proofId = await usableProof(repo, commit);
  return proofId === null ? null : gateOfProof(proofId);
}

async function gateOfProof(proofId: string): Promise<TargetGate> {
  const proof = await proofView(proofId);
  if (proof.state === "running") return { state: "pending", proof: proofId };
  if (proof.state === "failing") return { state: "failing", proof: proofId, step: proof.failing?.step ?? "" };
  return GREEN;
}

// ---- the runner ----

function log(id: string, text: string): void {
  console.error(`${new Date().toISOString()} proof ${id.slice(0, 8)}: ${text}`);
}

/**
 * Runs proof `id`: worktree, `after_create`, `merge_gates`, then removes the worktree and records the end, which it
 * answers. One stopped by `stop` records no end and answers null: the proof reads as interrupted.
 */
export async function runProof(id: string, stop: AbortSignal): Promise<EndedProof | null> {
  const runner = new CommandRunner();
  stop.addEventListener("abort", () => runner.cancel());
  const { declaration, dependencies } = await readProof(id);
  const path = proofWorktree(declaration);
  let steps: GateStep[] = [];
  let end: Omit<End, "at" | "steps"> = { state: "passed" };
  let tracker: GateTracker | null = null;
  const fail = async (step: string, output: string) => {
    await writeFile(failingLogPath(id), output, "utf8");
    end = { state: "failing", step, tail: outputTail(output), log: failingLogPath(id) };
  };
  try {
    await git(runner.cleanup, declaration.repo, ["worktree", "prune"]);
    await git(runner.cleanup, declaration.repo, ["worktree", "add", "--quiet", "--detach", path, declaration.commit]);
    if (dependencies !== null) await linkDependencies(path, dependencies.plan, dependencies.dependencies);
    const { config } = await loadTaskFiles(runner.cleanup, path, declaration.commit);
    let hooked = true;
    let hook: CommandResult | undefined;
    try {
      const exec: Exec = async (argv, options) => {
        hook = await runner.run(argv, options);
        return hook;
      };
      await runAfterCreate(exec, path, config.hooks.after_create);
    } catch (error) {
      hooked = false;
      // The log gets the hook's whole output, the error only its tail.
      await fail("hooks.after_create", hook === undefined ? errorText(error) : `${errorText(error)}\n\n${hook.output}`);
    }
    if (hooked) {
      log(id, "gates");
      tracker = await trackGates(id, config.merge_gates);
      const gateRun = await runGates(config.merge_gates, { onProgress: tracker.from(0), recordAs: { kind: "proof", wave: null, plan: null, task: null }, root: path, exec: runner.run, cleanup: runner.cleanup, gatesQueue: config.gates, stop: () => stop.aborted });
      steps = gateRun.steps;
      if (gateRun.failing !== null) await fail(gateRun.failing.argv.join(" "), gateRun.failing.output);
      if (gateRun.verdict === "flaky") end = { state: "flaky" };
    }
  } catch (error) {
    await fail("the proof's worktree", errorText(error));
  } finally {
    await (tracker as GateTracker | null)?.end();
    await removeWorktree(runner.cleanup, declaration.repo, path).catch((error: unknown) => log(id, `the worktree stays: ${errorText(error)}`));
  }
  if (stop.aborted) {
    log(id, "stopped: no end is recorded");
    return null;
  }
  await proofLog(id).event({ ...end, steps }, "factory");
  log(id, end.state);
  return { id, repo: declaration.repo, branch: declaration.branch, state: end.state };
}
