/**
 * Declaring a wave (`declareWave`) and adding its tasks (`addWaveTasks`), with the checks of their params; both answer
 * the given tasks' paths in `files` and `reads` that the wave's code does not hold yet (`newPaths`).
 * - `declareWave` declares a wave in full or not at all: a step that fails leaves no branch, no record, no task. What
 *   the undo cannot remove is named in the thrown error
 * - A plan's wave that gets a gate proof starts on its central branch synced with the plan's target
 * - A wave with upstreams waits in the queue (`wave-queue.ts`): one with `after`, or one whose goals link to other goals
 *   (`wave-links.ts`; its record says `isQueued` and stores no upstreams). Any other starts at once on a base proof
 *   (`central-worktree/proof.ts`), or on none when a wave's merge or a plan's landing produced its base; on a base whose
 *   recorded proof a gate failed it is blocked (`gates`) from the start
 * - A plan's fix wave, declared for a conflict of its plan's branch with the plan's target (`WaveInput.conflict`) or for
 *   another landing stop (`WaveInput.repairsTarget`), starts at once on that branch as it is, without sync or proof:
 *   neither can hold back what repairs the branch
 * - A wave with `specifications` is recorded under the plan-records lock, after a look that its goals still belong to its
 *   plan (`withGoalsKept`); the sync, the proof, the fork and the runner's start stay outside that lock
 * - The plan's steps (`WavePlanSteps`) come from the caller in plan/ or actions/: plan/ lies above wave
 * - A declared wave records its `wave` run fact (contract run-facts) once it stands: it puts the wave into the covered
 *   waves; recording never fails the declaration
 * - A plan's wave stores its cross-repository `dependencies` (contract dependency-checkouts), fixed for its life; one
 *   declared without them gets its plan store's (`storeDependencies`)
 */
import { realpath, rm } from "node:fs/promises";
import type { Reads } from "agent-definitions/contracts";
import { cleanUpCentral, forkCentral, proveCentral, type LandedCommits } from "../central-worktree/central.ts";
import { waveContracts } from "./contracts.ts";
import { cancelTask, findTask } from "./wave-task-steps.ts";
import { checkedOutBranch, git } from "../base/git.ts";
import { deleteTask, localBranchExists, type RunnerEnv, requireTarget } from "../task/launch.ts";
import { runCommand } from "../base/run.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { requireModels } from "../base/models.ts";
import type { PlanState, StoredSettings, ThinkingLevel, WaveDeclaration, WaveDependency, WaveOverrides, WaveStage } from "../answers.ts";
import { loadSettings } from "../base/config.ts";
import { registeredRepos } from "../base/home.ts";
import { resolveSettings, roleModel, coderModels } from "../base/settings.ts";
import { requireCommitTitle, requireConventionalTitle } from "../task/commitmsg.ts";
import { attemptUndo, FactoryError, ifMissing, isRecord, nonEmpty, oneLine, short, withLeftovers } from "../base/util.ts";
import { waveCentral, waveClosed, type NewWaveEvent, type WaveFold } from "./wave-record.ts";
import { appendWaveEvent, appendWaveEvents, createWave, findWave, listWaves, readWave, removeWave, planNameOf, pokeWaveRunner, stopWaveRunners, storeDependencies, waveDir, waveRecords } from "./wave-store.ts";
import { checkTaskGraph, isOpenTask, unreachableKeys, validateTaskSpecs, checkFileOverlaps, taskPaths, type TaskStates } from "./wave-tasks.ts";
import { newPathsOf } from "../agents/reads.ts";
import { lookWave, taskView, waveTaskViews } from "./wave-views.ts";
import type { PlanConflict } from "./wave-fixes.ts";
import { isWaveMerge, redBaseBlock } from "./wave-proof-gate.ts";
import { resolveAfter } from "./wave-queue.ts";
import { hasGoalUpstreams } from "./wave-links.ts";

/** The name of the central branch of a wave `tag` on `target`: `<target>-<tag with "/" as "-">`. */
export function waveCentralBranchName(target: string, tag: string): string {
  return `${target}-${tag.replaceAll("/", "-")}`;
}

/**
 * Frees an existing central branch that only cancelled waves name, so `waves.start` may declare its tag again: deleted,
 * or renamed after the newest of those waves when it has commits the target lacks.
 */
async function freeCancelledWavesBranch(repo: string, branch: string, target: string, tag: string): Promise<void> {
  const holders = (await listWaves({ repo, scope: "all" })).filter(({ fold }) => fold.branch === branch);
  if (holders.length === 0 || holders.some(({ fold }) => fold.stage !== "cancelled")) {
    throw new FactoryError("refused", `${repo}: the wave's central branch ${branch} exists already (another wave of tag ${tag} on ${target}?)`);
  }
  const newest = holders.reduce((latest, wave) => (wave.fold.createdAt > latest.fold.createdAt ? wave : latest)).fold;
  // Two waves can share a branch name on different targets: its commits are judged against the new wave's.
  const { isBranchKept } = await cleanUpCentral({ ...waveCentral(newest), target });
  if (!isBranchKept) return;
  const renamed = await runCommand(["git", "branch", "-m", branch, `${branch}-${newest.id.slice(0, 8)}`], { cwd: repo });
  if (renamed.exitCode !== 0) throw new FactoryError("failed", `${repo}: freeing the wave's central branch ${branch} failed: ${oneLine(renamed.output)}`);
}

/**
 * The tasks the new `specs` replace (the orchestrator's `waves.add` with `replaces`), by the old key the new one: each old
 * one a task of the wave not done, which `waves.add` cancels. Throws a `FactoryError` `refused`.
 */
function replacements(specs: readonly unknown[], fold: WaveFold, states: TaskStates): Map<string, string> {
  const replacing = new Map<string, string>();
  for (const spec of specs) {
    if (!isRecord(spec) || spec.replaces === undefined) continue;
    const old = String(spec.replaces);
    if (!fold.tasks.some((task) => task.key === old) || states.get(old) === "done") throw new FactoryError("refused", `task ${String(spec.key)} replaces ${old}, which is no task of the wave that is not done`);
    replacing.set(old, String(spec.key));
  }
  return replacing;
}

/** A task's `after` with each replaced key swapped for its replacement. */
function retargetedAfter(task: WaveFold["tasks"][number], replacing: ReadonlyMap<string, string>): string[] {
  return (task.after ?? []).map((key) => replacing.get(key) ?? key);
}

/** The new task takes each replaced one's place in every `after`. */
function retargetEvents(fold: WaveFold, replacing: ReadonlyMap<string, string>): NewWaveEvent[] {
  const waiting = fold.tasks.filter((task) => (task.after ?? []).some((key) => replacing.has(key)));
  return waiting.map((task) => ({ kind: "update", key: task.key, after: retargetedAfter(task, replacing) }));
}

/** A `specifications` param: specification ids, duplicates dropped, order kept; undefined when not given. */
export function specificationIds(action: string, specifications: unknown): string[] | undefined {
  if (specifications === undefined) return undefined;
  const isIdList = Array.isArray(specifications) && specifications.every((id) => typeof id === "string");
  if (!isIdList) throw new FactoryError("invalid", `${action}: specifications must be an array of specification ids`);
  return [...new Set(specifications)];
}

/** Refuses `after` for a wave that serves goals: what it waits for follows from its goals' links, a second list would contradict them. */
export function refuseNamedUpstreams(action: string, after: readonly string[] | undefined, specifications: readonly string[] | undefined): void {
  if (after === undefined || specifications === undefined || specifications.length === 0) return;
  throw new FactoryError("refused", `${action}: the wave serves goals (${specifications.join(", ")}) and waits for what they link to: change their links with graph.apply, not after`);
}

/**
 * Refuses a wave's title as `invalid`: without a goal it is the title of the wave's commit; with one it is only shown,
 * as the orchestrator writes the commit's title, and needs the conventional form alone.
 */
export function requireWaveTitle(action: string, title: string, goal: string | undefined): void {
  const requireTitle = goal === undefined ? requireCommitTitle : requireConventionalTitle;
  requireTitle(`${action}: title`, title);
}

/** What a wave is declared from: `waves.start`'s params, checked by its schema, its tag checked and its repo the primary checkout. */
export interface WaveInput {
  repo: string;
  tag: string;
  title: string;
  request?: string;
  tasks?: unknown[];
  goal?: string;
  specifications?: string[];
  /** Of the wave's goal, for its orchestrator. */
  reads?: Reads;
  thinking?: ThinkingLevel;
  plan?: string;
  after?: string[];
  contracts?: string[];
  /** A plan wave's cross-repository dependencies; absent: its plan store's. */
  dependencies?: WaveDependency[];
  overrides?: StoredSettings;
  /** The conflict of the plan's central branch that the first of `tasks` resolves; only the plan's own steps give one. */
  conflict?: PlanConflict["conflict"];
  /** `tasks` repair the tip of the plan's central branch, known not to hold; only the plan's own steps set it. */
  repairsTarget?: boolean;
}

/** Who declares: `cwd` names the target of a wave without a plan (its checked-out branch). */
export type DeclareContext = { cwd: string | undefined; env: RunnerEnv | undefined; origin: string | undefined };

/** The plan steps of declaring or updating a wave (`WAVE_PLAN_STEPS` in `plan-store.ts`), run where its checks reach them. */
export type WavePlanSteps = {
  /** Refuses `ids` the plan store `plan` has no specification of, naming `action`. */
  requireSpecifications: (action: string, plan: string, ids: readonly string[]) => Promise<void>;
  /**
   * Runs `write`, which gives the goals `ids` of the plan store `plan` a wave, under the plan-records lock, once
   * `requireSpecifications` passed under it. The caller holds no wave's log lock.
   */
  withGoalsKept: <Written>(action: string, plan: string, ids: readonly string[], write: () => Promise<Written>) => Promise<Written>;
  /** The plan of a store; null for a store without a plan log. */
  readPlan: (plan: string) => Promise<PlanState | null>;
  /** Brings the plan's target into its central branch; refuses on a conflict. */
  syncCentralBranch: (plan: PlanState) => Promise<void>;
  /** Whether a plan's landing produced the commit: a wave starts on it without a proof. */
  isPlanLanding: LandedCommits["isPlanLanding"];
};

/** Declares a wave (`waves.start`) and pokes its runner; answers its view. */
export async function declareWave(params: WaveInput, { cwd, env, origin }: DeclareContext, planSteps: WavePlanSteps) {
  const { tag, conflict } = params;
  const title = nonEmpty(params.title);
  const request = nonEmpty(params.request);
  if (title === undefined) throw new FactoryError("invalid", "waves.start needs a title that is not empty");
  if (params.plan !== undefined && nonEmpty(params.plan) === undefined) throw new FactoryError("invalid", "waves.start: plan must not be empty");
  const goal = nonEmpty(params.goal);
  requireWaveTitle("waves.start", title, goal);
  if (goal === undefined && request === undefined) throw new FactoryError("invalid", "waves.start needs a goal or a request (an instruction for the wave's reviewer) that is not empty");
  if (goal === undefined && params.tasks === undefined) throw new FactoryError("invalid", "waves.start needs tasks, a goal (its orchestrator writes the tasks) or both");
  if (goal !== undefined && params.plan === undefined) throw new FactoryError("invalid", "waves.start: a wave with a goal needs a plan");
  const specifications = specificationIds("waves.start", params.specifications);
  refuseNamedUpstreams("waves.start", params.after, specifications);
  if (specifications !== undefined && params.plan === undefined) throw new FactoryError("invalid", "waves.start: specifications need a plan");
  const isFixWave = conflict !== undefined || params.repairsTarget === true;
  const specs = params.tasks === undefined ? [] : validateTaskSpecs(params.tasks, [], isFixWave ? "factory" : "action");
  const isServingGoals = specifications !== undefined && specifications.length > 0;
  if (isServingGoals) await planSteps.requireSpecifications("waves.start", params.plan as string, specifications);
  const contracts = await waveContracts(params.plan, params.contracts);
  const dependencies = params.dependencies ?? (params.plan === undefined ? [] : await storeDependencies(params.plan));
  const { repo } = params;
  if (!(await registeredRepos()).includes(repo)) throw new FactoryError("not_found", `${repo} is not registered, add it with repos.add first`);
  const stored = await loadSettings(repo);
  // Resolved once, here: the wave's tasks, review and merge read only the declaration.
  // DECISION GATE: Wave rounds limit and models: factory, from repo settings over the caller's overrides, copied to the wave
  const { maxRounds, models, roles } = resolveSettings([stored, params.overrides ?? {}]);
  const overrides: WaveOverrides = { maxRounds, models, roles };
  const tiers = { models, roles };
  // DECISION GATE: Models a wave needs: factory, reviewer, a coder per task spec tier, an orchestrator only when the wave has a goal
  await requireModels({ reviewer: roleModel(tiers, "reviewer"), ...coderModels(tiers, specs), ...(goal === undefined ? {} : { orchestrator: roleModel(tiers, "orchestrator") }) });
  // A plan's wave reads its target from the plan alone, whatever the caller's cwd.
  const plan = params.plan === undefined ? null : await planSteps.readPlan(params.plan);
  const target = plan?.branch ?? (await checkedOutBranch(runCommand, cwd));
  await requireTarget(repo, target);
  const branch = waveCentralBranchName(target, tag);
  if ((await runCommand(["git", "check-ref-format", "--branch", branch], { cwd: repo })).exitCode !== 0) {
    throw new FactoryError("invalid", `waves.start: ${branch} (target and tag) is no valid branch name`);
  }
  // Every wave, however long ago it ended: a plan may go on days after its last wave merged.
  const waves = params.after === undefined ? [] : await listWaves({ repo, scope: "all" });
  const after = resolveAfter(params.after, waves, { id: "", tag, plan: params.plan ?? null, target }, "waves.start");
  const hasLinkedGoals = plan !== null && specifications !== undefined && (await hasGoalUpstreams(plan.brainstormRepo, specifications));
  const isQueued = after.length > 0 || hasLinkedGoals;
  checkFileOverlaps(specs);
  // The tip proven below holds what landed on the plan's target meanwhile; a queued wave starts on the tip of its later start.
  if (plan !== null && !isQueued && !isFixWave) await planSteps.syncCentralBranch(plan);
  // Last of the checks: freeing changes git state, so a refused start leaves it as it was.
  if (await localBranchExists(repo, branch)) await freeCancelledWavesBranch(repo, branch, target, tag);
  // A queued wave's central branch moves to the target's tip when it starts (`startQueuedWave`); any other starts at once, its tasks wait for the proof.
  const base = await git(runCommand, repo, ["rev-parse", "--verify", `refs/heads/${target}^{commit}`]);
  const proofDependencies = params.plan === undefined ? null : { plan: planNameOf(params.plan), dependencies };
  // A queued wave's base is not the commit it starts on: nothing to prove yet.
  const proof = isQueued || isFixWave ? null : await proveCentral(repo, target, base, origin ?? null, env ?? process.env, { dependencies: proofDependencies, isWaveMerge, isPlanLanding: planSteps.isPlanLanding });
  const declaration: WaveDeclaration = {
    id: crypto.randomUUID(),
    repo,
    tag,
    plan: params.plan ?? null,
    title,
    ...(request === undefined ? {} : { request }),
    ...(goal === undefined ? {} : { goal }),
    ...(isServingGoals ? { specifications } : {}),
    ...(params.reads?.length ? { reads: params.reads } : {}),
    // DECISION GATE: Wave thinking level: the caller of waves.start (supervisor); stored on the declaration, absent = DEFAULT_THINKING
    ...(params.thinking === undefined ? {} : { thinking: params.thinking }),
    branch,
    target,
    base,
    ...(after.length > 0 ? { after } : {}),
    ...(hasLinkedGoals ? { isQueued: true } : {}),
    ...(proof === null ? {} : { proof }),
    ...(contracts === undefined ? {} : { contracts }),
    ...(dependencies.length > 0 ? { dependencies } : {}),
    origin: origin ?? null,
    createdAt: new Date().toISOString(),
    overrides,
  };
  const blockedAtStart = await redBaseBlock(declaration);
  // Declared in full or not at all: a step that fails undoes the branch, the record and any task a runner started.
  await forkCentral({ ...waveCentral(declaration), base }, async () => {
    try {
      if (isServingGoals) await planSteps.withGoalsKept("waves.start", params.plan as string, specifications, () => createWave(declaration));
      else await createWave(declaration);
      if (conflict !== undefined) await appendWaveEvent(declaration.id, { kind: "conflict", key: specs[0].key, ...conflict });
      if (specs.length > 0) await appendWaveEvent(declaration.id, { kind: "tasks", tasks: specs });
      for (const event of blockedAtStart) await appendWaveEvent(declaration.id, event);
      await pokeWaveRunner(declaration.id, env);
    } catch (error) {
      throw withLeftovers(error, await undoWaveStart(declaration.id));
    }
  });
  await recordWaveFact(declaration);
  return { wave: (await lookWave(declaration.id)).view, newPaths: await newPathsOf(repo, base, taskPaths(specs)) };
}

/** Adds `tasks` (`waves.add`'s, unchecked specs) to the wave `waveId` names and pokes its runner; answers its view and `newPaths`. */
export async function addWaveTasks(waveId: string, tasks: unknown[], env: RunnerEnv | undefined) {
  const file = await findWave(waveId);
  const { id } = file.declaration;
  // Task states only move on: pending tasks that can never start now never will (a cancel is final).
  const current = file.fold;
  const { states } = await waveTaskViews(current);
  // The models list is read before the log lock; the specs are checked again under it. `waves.start` checked the
  // default coder tier; only a task naming its tier can bring a model the wave has not checked.
  const specs = validateTaskSpecs(tasks, current.tasks);
  const tieredSpecs = specs.filter((spec) => spec.model !== undefined);
  if (tieredSpecs.length > 0) await requireModels(coderModels(resolveSettings([file.declaration.overrides]), tieredSpecs));
  let replaced: string[] = [];
  // Checked and appended under the log lock: a runner's stage change after it loses, never the added tasks.
  await appendWaveEvents(id, (fold) => {
    if (waveClosed(fold.stage)) throw new FactoryError("refused", `wave ${short(id)} is ${fold.stage}, it takes no more tasks`);
    const added = validateTaskSpecs(tasks, fold.tasks);
    const replacing = replacements(tasks, fold, states);
    // The retarget events rewrite `after` the same way, so every check sees the order as it will stand.
    const retargeted = fold.tasks.map((task) => ({ ...task, after: retargetedAfter(task, replacing) }));
    checkTaskGraph([...added, ...retargeted]);
    // A replaced task is cancelled below.
    const open = retargeted.filter((task) => !replacing.has(task.key) && isOpenTask(task, states));
    checkFileOverlaps([...open, ...added]);
    // The supervisor acts on a wave whose pending tasks can never start: they leave it (count as cancelled).
    // A replaced task that never started is dropped with them; one that started is cancelled after the append.
    replaced = [...replacing.keys()];
    const replacedPending = fold.tasks.filter((task) => replacing.has(task.key) && !task.started).map((task) => task.key);
    const addedPending = added.map((task) => ({ ...task, started: false, sessionId: null }));
    const unreachable = unreachableKeys({ tasks: [...retargeted, ...addedPending] }, states);
    const unreachableBefore = unreachable.filter((key) => fold.tasks.some((task) => task.key === key));
    const dropped = [...new Set([...unreachableBefore, ...replacedPending])];
    const events: NewWaveEvent[] = [{ kind: "tasks", tasks: added, ...(dropped.length > 0 ? { dropped } : {}) }, ...retargetEvents(fold, replacing)];
    // A wave that never started (queued, or blocked at its start) waits for its waves again.
    const builds: WaveStage = fold.started ? "building" : "queued";
    // The orchestrator's `waves.add` leaves the wave orchestrating: it builds once the orchestrator is done.
    if (fold.stage !== builds && fold.stage !== "orchestrating") events.push({ kind: "stage", stage: builds, reason: null });
    return events;
  });
  // After the append: the new task stands before the old one goes, so a failed cancel leaves no gap.
  const startedReplaced = (await readWave(id)).fold.tasks.filter((task) => replaced.includes(task.key) && task.started);
  for (const task of startedReplaced) {
    const record = await findTask(task.id);
    if ((await taskView(record)).state === "cancelled") continue;
    await cancelTask(record, env);
  }
  // Before the poke: the runner may move the branch.
  const newPaths = await newPathsOf(file.declaration.repo, `refs/heads/${file.declaration.branch}`, taskPaths(specs));
  await pokeWaveRunner(id, env);
  return { wave: (await lookWave(id)).view, newPaths };
}

/** Records the declared wave's `wave` run fact. */
async function recordWaveFact({ id, plan, repo, base, createdAt }: WaveDeclaration): Promise<void> {
  await recordRunFact({ fact: "wave", at: createdAt, wave: id, plan, repo, base });
}

/** Undoes a `waves.start` that failed midway (its runner, tasks, home and record); resolves with what it left over. */
async function undoWaveStart(id: string): Promise<string[]> {
  const leftovers: string[] = [];
  await attemptUndo(leftovers, `the runner of wave ${id}`, () => stopWaveRunners(id));
  await attemptUndo(leftovers, `the tasks of wave ${id}`, async () => {
    for (const record of await waveRecords(id)) await attemptUndo(leftovers, `task ${record.id}`, () => deleteTask(record));
  });
  await attemptUndo(leftovers, `the folder of wave ${id}`, async () => {
    // Null when the start failed before the wave had a folder.
    const home = await ifMissing(realpath(waveDir(id)), null);
    if (home !== null) await rm(home, { recursive: true, force: true });
  });
  await attemptUndo(leftovers, `the record of wave ${id}`, () => removeWave(id));
  return leftovers;
}
