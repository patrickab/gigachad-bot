/**
 * A plan's landing (`plans.finish`, `actions-plans.ts`): its central branch, synced with its target and proven green,
 * lands on the target through `landCentral` and `followLanding` of `central/`; a fresh landing writes the plan's report,
 * appends its owner notes (`owner-notes.ts`), notes its card and runs the approval again (`plan-approval.ts`).
 * - However a call ends, a landed store starts the plans due since (`plan-due.ts`), outside the landing's lock
 * - A landing stop (conflict, worktree changes that do not apply, red proof or merge gate) declares the plan's fix wave
 *   `<plan name>/fix-<n>` instead of failing (`declareFixWave`, its fix text and markers commit from `targetConflictFix`,
 *   `worktreeConflictFix`, `gateFailureFix`); past `PLAN_FIX_WAVES` it fails. The wave starts in the current release
 *   (`startInRelease`, contract release-starts), the landing itself runs in the caller's
 * - The fix wave works by the `factory.yaml` of its markers commit, so that file never holds markers: the target's version
 *   (for worktree changes the synced central tip's) stands there whole and the fix's request says so. A conflict in a file
 *   it protects fails the landing at once, central and its worktree untouched: no task could resolve it
 * - A landing whose move collides with uncommitted files of the target's checkout (the owner's) waits: nothing moved,
 *   nothing recorded, the files told once per central tip (`waitOnCheckout`); the ended wave's runner tries again
 * - What must follow a move of the target survives the process: the landing's intent (`LandingIntent`) is written right
 *   before the move and removed after its last step. While it stands with its commit on the target, the next call only
 *   finishes that landing (`finishLanding`): each step asks whether it happened. A step that throws ends the landing: it
 *   is told, not repeated. The due plans' sweep wakes a wave of the plan for it (`plan-due.ts`)
 * - A landing covers the waves it read, not those declared until it is recorded (`newlyCoveredWaves`)
 * - The report and the card lie above plan: `landPlanStore` (`views/plan-card.ts`) hands them down (`LandingCaller`)
 * - The landing records one changelog entry per merged wave it covers first (`CentralLanding.changelog`)
 * - A module map that could not be rendered into the landing commit is told in the landing note
 * - The central branch's proof and the central worktree's merge gates see the plan store's cross-repository
 *   dependencies (`storeDependencies`, linked by `linkDependencies`; contract dependency-checkouts)
 * - Consumes: `landCentral` (the merge, its commits kept) and `followLanding` of `central/`, `moveBranch` of the package
 *   `merge-queue` for a fix wave's markers commit
 * - Provides: `finishPlan`, one repository's landing of a plan
 */
import { mkdir, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { moveBranch } from "merge-queue";
import { card, type FactoryCard } from "../base/card.ts";
import { linkDependencies } from "../base/dependency-checkouts.ts";
import { CONFIG_PATH, loadTaskFiles, mergedTreeWithConfigOf, pathsMatching, type FactoryConfig } from "../base/config.ts";
import { commitSubjects, git, isAncestor, mergeTrees } from "../base/git.ts";
import { withLock } from "../base/lock.ts";
import { isSandboxCall, runCommand, timedOut } from "../base/run.ts";
import { startInRelease } from "../base/release-call.ts";
import { currentFactoryRoot } from "../base/release-roots.ts";
import { factoryHome } from "../base/home.ts";
import { errorText, FactoryError, fileStamp, outputTail } from "../base/util.ts";
import type { PlanState } from "../answers.ts";
import type { RunnerEnv } from "../task/launch.ts";
import { type FailedGateRun, type MergeResult } from "../task/merge.ts";
import { failingProof, followLanding, landCentral, proofView, proveCentral, redProof, syncCentral, syncMoveError, targetMoved, tipOf, type CentralSync } from "../central/central.ts";
import { configConflictText } from "../wave/wave-fixes.ts";
import { waveFinal, waveLanding, type WaveFile } from "../wave/wave-record.ts";
import { noteToSupervisor, planNameOf, storeDependencies } from "../wave/wave-store.ts";
import { declareWave } from "../wave/wave-declare.ts";
import { appendPlanEvent, clearLandingIntent, readPlanState, writeLandingIntent, type LandingIntent } from "./plan-state.ts";
import { isLandedWith, landingLockPath, lastEndedWave, manualTargetMergeText, newlyCoveredWaves, planCentral, planSpecifications, primaryRepo, syncConflictText, unfinishedLanding, WAVE_PLAN_STEPS, wavesOfPlan } from "./plan-store.ts";
import { startApprovedPlan } from "./plan-approval.ts";
import { pokeDuePlans } from "./plan-due.ts";
import { landedCommits } from "./sync-facts.ts";
import { appendOwnerNotes, ownerNotesPath, waveOwnerNotes } from "./owner-notes.ts";

/** What a landing covers first: the ids of the waves no earlier landing covered, and their owner entries it appended. */
export type LandingScope = { waves: string[]; ownerNotes: number };

/** What a landing needs of its caller: whom it reports to, and the plan's report and card, which lie above plan. */
export interface LandingCaller {
  origin: string | undefined;
  env: RunnerEnv | undefined;
  writePlanReport(store: string): Promise<void>;
  planCard(store: string, scope: LandingScope): Promise<FactoryCard>;
}

/** `finishPlan` with the plan's report and card bound (`landPlanStore`, `views/plan-card.ts`), as the plan stage is handed it. */
export type LandPlanStore = (plan: string, caller: Pick<LandingCaller, "origin" | "env">) => Promise<PlanLanding>;

/**
 * Lands the central branch on the plan's target with `landCentral`: its tip proven green
 * first (`proveCentral`). A central branch holding the target fast-forwards it; one behind gets the target merged in, which
 * the merge gates then run on.
 */
export async function finishPlan(plan: string, caller: LandingCaller): Promise<PlanLanding> {
  // Waves of one plan ending together each call plans.finish from their own runner: one landing at a time, across processes.
  try {
    return await withLock(landingLockPath(plan), `plan ${plan} is being landed`, Infinity, async () => {
      // Read under the lock: a landing that held it before changed the plan.
      const state = await readPlanState(plan);
      if (state === null) throw new FactoryError("not_found", `plans.finish: ${plan} is no plan store; give the plan store <repo dir>/<plan name>`);
      return landPlan(state, caller);
    });
  } finally {
    // Also when a step after the landing failed (the push, a hook): the store has landed all the same.
    const state = await readPlanState(plan);
    if (state !== null && state.landed !== null) await pokeDuePlans(state.brainstormRepo, { env: caller.env });
  }
}

/**
 * What `plans.finish` answers: landed (`alreadyLanded`, `push`), waiting for its `proof` or for the target checkout's
 * uncommitted files it collides with (`checkoutCollides`), or handed to its `fixWave`.
 */
export interface PlanLanding {
  plan: string;
  branch: string;
  target: string;
  commit: string;
  alreadyLanded?: boolean;
  push?: string | null;
  proof?: string;
  checkoutCollides?: string[];
  fixWave?: { id: string; tag: string };
}

async function isTipOnTarget({ repo, target }: PlanState, tip: string): Promise<boolean> {
  return isAncestor(runCommand, repo, tip, `refs/heads/${target}`);
}

/** How many fix waves a plan's landing stops declare; past it a stop fails the landing. */
export const PLAN_FIX_WAVES = 3;

/** The next fix wave of a plan: `<plan name>/fix-<n>`, after the plan's merged wave that ended last. */
type FixSlot = { n: number; tag: string; after: string };

/** The plan's next fix wave; null past `PLAN_FIX_WAVES` or without a merged wave to start after. */
function nextFixSlot(plan: PlanState, waves: WaveFile[]): FixSlot | null {
  const prefix = `${planNameOf(plan.plan)}/fix-`;
  const n = waves.filter((wave) => wave.declaration.tag.startsWith(prefix)).length + 1;
  const lastMerged = lastEndedWave(waves.filter((wave) => wave.fold.stage === "merged"));
  if (n > PLAN_FIX_WAVES || lastMerged === undefined) return null;
  return { n, tag: `${prefix}${n}`, after: lastMerged.declaration.id };
}

/** A landing that did not land and declared no fix wave: recorded, then thrown. */
async function failLanding(plan: PlanState, why: string): Promise<never> {
  const reason = `plans.finish: ${plan.branch} did not land on ${plan.target}: ${why}`;
  await appendPlanEvent(plan.plan, { kind: "landing_failed", reason });
  throw new FactoryError("failed", reason);
}

/**
 * Finishes an interrupted landing and nothing else, whatever waves came since; a sandbox call only answers its commit.
 * `alreadyLanded` when the target holds the central tip: an earlier caller landed it, nothing runs again. Else the
 * target is synced into the central branch first (`syncPlanCentral`). `proof` (with the synced `commit`) while that
 * tip's proof runs: its runner pokes the plan's last wave when it ends, whose runner lands the plan then.
 * - A stop (a conflict with the target, worktree changes that do not apply, a red proof or merge gate) declares the
 *   plan's fix wave (`declareFixWave`) and answers `fixWave`; past `PLAN_FIX_WAVES`, or when a conflicting file is
 *   protected, it fails the landing
 */
async function landPlan(plan: PlanState, caller: LandingCaller): Promise<PlanLanding> {
  const { env } = caller;
  const wavesReadAt = new Date().toISOString();
  const waves = await wavesOfPlan(plan);
  const interrupted = await unfinishedLanding(plan);
  if (interrupted !== null) {
    if (isSandboxCall()) return { plan: plan.plan, branch: plan.branch, target: plan.target, commit: interrupted.commit, alreadyLanded: true };
    const { config } = await loadTaskFiles(runCommand, plan.repo, interrupted.commit);
    return finishLanding(plan, waves, interrupted, config, caller);
  }
  const open = waves.filter((wave) => !waveFinal(wave.fold.stage)).map((wave) => wave.declaration.tag);
  if (open.length > 0) throw new FactoryError("refused", `plans.finish: the waves ${open.join(", ")} are not merged or cancelled; wait for them or cancel them`);
  const unserved = await unservedSpecifications(plan, waves);
  if (unserved.length > 0) {
    const reason = `plans.finish: the specifications ${unserved.join(", ")} of ${plan.plan} have no merged wave; merge a wave serving each or remove it from the plan`;
    await appendPlanEvent(plan.plan, { kind: "landing_failed", reason });
    throw new FactoryError("refused", reason);
  }

  const { target } = plan;
  const landedTip = await git(runCommand, plan.repo, ["rev-parse", `refs/heads/${plan.branch}`]);
  if (await isTipOnTarget(plan, landedTip)) {
    // A wave declared after the landing that brought no commit (cancelled) leaves the tip landed: the plan is landed again.
    // Judged from the waves checked above: a wave declared since is still open, the landing must not cover it.
    if (!isLandedWith(plan, waves)) {
      // The new event covers every wave read above: their owner notes are written first.
      await appendOwnerNotes(plan.plan, newlyCoveredWaves(plan, waves));
      // Another tip than the last landing's came from outside, e.g. by a sync at a wave's start: no gates ran on it here.
      const foundOnTarget = plan.landed?.commit === landedTip ? plan.landed.foundOnTarget : true;
      await appendPlanEvent(plan.plan, { kind: "landed", target, commit: landedTip, wavesReadAt, foundOnTarget });
      await targetMoved(plan.repo, target);
    }
    return { plan: plan.plan, branch: plan.branch, target, commit: landedTip, alreadyLanded: true };
  }
  const slot = nextFixSlot(plan, waves);
  const central = planCentral(plan);
  const sync = await syncCentral(central);
  if (sync.conflicts.length > 0) {
    if (slot === null) return failLanding(plan, syncConflictText(plan, sync.conflicts));
    return declareFixWave(plan, slot, await targetConflictFix(plan, sync.tip, await tipOf(plan.repo, target)), caller);
  }
  if (sync.refusedMove !== undefined) {
    if (slot === null) throw syncMoveError(central, sync.refusedMove.output);
    return declareFixWave(plan, slot, await worktreeChangesFix(plan, slot, sync.refusedMove), caller);
  }
  const { tip } = sync;
  const red = (await redProof(plan.repo, tip))?.failing;
  if (red && slot !== null) return declareFixWave(plan, slot, gateFailureFix(plan, tip, red), caller);
  // Without an origin: a failing proof is the fix wave's to handle, not a supervisor notice.
  // proveCentral answers a passed proof of the tip or a running one; a failed one is never reused, so a new proof runs.
  const dependencies = { plan: planNameOf(plan.plan), dependencies: await storeDependencies(plan.plan) };
  const proofId = await proveCentral(plan.repo, plan.branch, tip, null, env ?? process.env, { dependencies, ...landedCommits });
  // Recorded, so the failing re-proof's poke finds this plan end handled (`landFinishedPlan`) and lands nothing again.
  if (red && proofId !== null) return failLanding(plan, `the last proof of ${plan.branch} at ${tip} failed at ${red.step}: ${red.tail} (full output ${red.log}); proof ${proofId.slice(0, 8)} proves it again, plans.finish lands it once it passes`);
  if (proofId !== null && (await proofView(proofId)).state === "running") {
    const failed = (await failingProof(plan.repo, tip))?.failing;
    if (failed) {
      const proving = `proof ${proofId.slice(0, 8)} proves it again and the plan lands by itself once it passes`;
      throw new FactoryError("failed", `plans.finish: the last proof of ${plan.branch} at ${tip} failed at ${failed.step}: ${failed.tail} (full output ${failed.log}); ${proving}`);
    }
    return { plan: plan.plan, branch: plan.branch, target, commit: tip, proof: proofId };
  }

  await linkDependencies(plan.worktree, dependencies.plan, dependencies.dependencies);
  const { config } = await loadTaskFiles(runCommand, plan.worktree, tip);
  // Synced, the central branch holds the target: its base is the target's tip, no stack commit.
  const base = await git(runCommand, plan.repo, ["merge-base", tip, `refs/heads/${target}`]);
  const recordAs = { kind: "plan", wave: null, plan: plan.plan, task: null } as const;
  let renderError: string | null = null;
  const renderFailed = (reason: string) => {
    renderError = reason;
  };
  const newlyCovered = newlyCoveredWaves(plan, waves);
  const merged = newlyCovered.filter((wave) => wave.fold.stage === "merged");
  const mergedAt = (wave: WaveFile): string => wave.fold.merge?.at ?? "";
  const changelog = merged.toSorted((left, right) => mergedAt(left).localeCompare(mergedAt(right))).map((wave) => ({ ...waveLanding(wave), commit: wave.fold.merge?.to }));
  const intentFor = (commit: string): LandingIntent => ({ commit, wavesReadAt, newlyCovered: newlyCovered.map((wave) => wave.declaration.id), renderError });
  const beforeMove = ({ commit }: { commit: string }) => writeLandingIntent(plan.plan, intentFor(commit));
  const { result } = await landCentral(central, { base, config, recordAs, provenCommit: tip, changelog, renderFailed, beforeMove });
  if (result.kind !== "merged") await clearLandingIntent(plan.plan);
  if (result.kind === "failed" && result.checkoutCollides !== undefined) return waitOnCheckout(plan, waves, tip, result.checkoutCollides);
  if (result.kind === "conflict" && slot !== null) return declareFixWave(plan, slot, await targetConflictFix(plan, tip, await tipOf(plan.repo, target), result.files), caller);
  if (result.kind === "gate_failed" && slot !== null) return declareFixWave(plan, slot, gateFailureFix(plan, tip, await gateFailure(plan, slot, result.run.failing)), caller);
  if (result.kind !== "merged") return failLanding(plan, landingFailure(plan, result));

  return finishLanding(plan, waves, intentFor(result.merge.commit), config, caller);
}

/**
 * What follows the move of the target to `landing.commit`: the landing is recorded, then pushed and its hook started
 * (`followLanding`, which starts a commit's hook once), then reported. `plan` is its state before this call; a step
 * an interrupted call did already is not done again.
 */
async function finishLanding(plan: PlanState, waves: WaveFile[], landing: LandingIntent, config: FactoryConfig, caller: LandingCaller): Promise<PlanLanding> {
  const { env, origin } = caller;
  const { branch, target } = plan;
  const { commit, wavesReadAt } = landing;
  const isRecorded = plan.landed?.commit === commit && plan.landed.wavesReadAt === wavesReadAt;
  if (!isRecorded) await appendPlanEvent(plan.plan, { kind: "landed", target, commit, wavesReadAt });
  try {
    const push = await followLanding(planCentral(plan), commit, { config, env: env ?? process.env, plan: plan.plan, origin }).catch((error: unknown) => {
      throw new FactoryError("failed", `plans.finish: ${errorText(error)}`);
    });
    await reportLanding(plan, waves, landing, caller);
    return { plan: plan.plan, branch, target, commit, alreadyLanded: false, push: push?.line ?? null };
  } finally {
    await clearLandingIntent(plan.plan);
  }
}

/**
 * A landing of the central tip `tip` that the target checkout's uncommitted `files` refused: the supervisor is told
 * once per tip, on the plan's last ended wave, whose runner tries the landing again until they are gone.
 */
async function waitOnCheckout(plan: PlanState, waves: WaveFile[], tip: string, files: string[]): Promise<PlanLanding> {
  const { branch, target } = plan;
  const waiting = `plan ${plan.plan} waits to land ${branch} at ${tip} on ${target}`;
  const wave = lastEndedWave(waves);
  const isUnreported = wave !== undefined && !wave.events.some((event) => event.kind === "note" && event.text.startsWith(waiting));
  if (isUnreported) {
    const text = [
      `${waiting}: the uncommitted changes of ${target}'s checkout (in ${await primaryRepo(plan.repo)} or a worktree of it) collide with it on ${files.join(", ")}; nothing moved, the checkout is as it was.`,
      "If a factory record of yours (a task, wave or plan) names these files, commit or remove the changes yourself; else they are the owner's: ask the owner to commit, stash or drop them.",
      "The plan lands by itself once they are gone.",
    ].join(" ");
    await noteToSupervisor(wave.declaration.id, text, null, "plan_failed");
  }
  return { plan: plan.plan, branch, target, commit: tip, checkoutCollides: files };
}

/**
 * The fix of worktree changes the sync's move could not carry: they are kept as a commit under
 * `refs/factory/plans/<plan name>/worktree-<n>`, the worktree is reset clean and synced again, then they are merged
 * onto the synced tip with their markers (`worktreeConflictFix`). A conflict in a protected file fails the landing before any of it.
 */
async function worktreeChangesFix(plan: PlanState, slot: FixSlot, { files }: NonNullable<CentralSync["refusedMove"]>): Promise<LandingFix> {
  const kept = await git(runCommand, plan.worktree, ["stash", "create"]);
  const targetTip = await tipOf(plan.repo, plan.target);
  const untouchable = await protectedWorktreeConflicts(plan, kept, targetTip);
  if (untouchable.length > 0) {
    const why = `${CONFIG_PATH} protects ${untouchable.join(", ")}, so no fix wave may resolve the conflict of ${plan.worktree}'s uncommitted changes with ${plan.target}`;
    return failLanding(plan, `${why}: commit or drop them there, then ${manualTargetMergeText(plan)}`);
  }
  const ref = `refs/factory/plans/${planNameOf(plan.plan)}/worktree-${slot.n}`;
  await git(runCommand, plan.repo, ["update-ref", "-m", `factory: the uncommitted changes of ${plan.worktree}`, ref, kept]);
  await git(runCommand, plan.worktree, ["reset", "-q", "--hard"]);
  const resynced = await syncCentral(planCentral(plan), targetTip);
  const isSynced = resynced.conflicts.length === 0 && resynced.refusedMove === undefined;
  if (!isSynced) throw new FactoryError("failed", `plans.finish: ${plan.branch} did not sync with ${plan.target} after its worktree's changes were kept under ${ref}; ${manualTargetMergeText(plan)}`);
  return worktreeConflictFix(plan, resynced.tip, kept, ref, files);
}

/** The files protected on the central tip synced with `targetTip` in which the uncommitted changes `kept` conflict with it; nothing moves. */
async function protectedWorktreeConflicts({ repo }: PlanState, kept: string, targetTip: string): Promise<string[]> {
  const central = await git(runCommand, repo, ["rev-parse", `${kept}^1`]);
  const base = await git(runCommand, repo, ["merge-base", central, targetTip]);
  const synced = await mergeTrees(runCommand, repo, base, central, targetTip);
  const merged = await mergeTrees(runCommand, repo, central, synced.tree, kept);
  const tree = await mergedTreeWithConfigOf(runCommand, repo, merged, synced.tree);
  return protectedConflicts(repo, tree, merged.conflicts);
}

/** The files of `conflicts` that the `factory.yaml` of `tree` protects: a fix task on that tree could not touch them. */
async function protectedConflicts(repo: string, tree: string, conflicts: string[]): Promise<string[]> {
  if (conflicts.length === 0) return [];
  const { config } = await loadTaskFiles(runCommand, repo, tree);
  return pathsMatching(conflicts, config.protected);
}

/** A failed merge gate of the landing, its whole output written to a log of its own. */
async function gateFailure(plan: PlanState, slot: FixSlot, failing: FailedGateRun["failing"]): Promise<{ step: string; tail: string; log: string }> {
  const log = join(factoryHome(), "landings", `${plan.plan.replaceAll("/", "-")}-fix-${slot.n}.log`);
  await mkdir(dirname(log), { recursive: true });
  await writeFile(log, failing.output, "utf8");
  return { step: failing.argv.join(" "), tail: outputTail(failing.output), log };
}

/**
 * Declares the plan's fix wave `slot` for a landing stop: the central branch moves to the fix's markers commit first
 * (guarded `moveBranch`), then `waves.start` with one task `fix` after the plan's last merged wave (no sync, no proof),
 * reporting to the landing caller's origin. Records `landing_failed` naming the wave; answers `fixWave`.
 */
async function declareFixWave(plan: PlanState, slot: FixSlot, fix: LandingFix, { env, origin }: LandingCaller) {
  const { repo, branch, target } = plan;
  const central = await tipOf(repo, branch);
  if (fix.markers !== null) {
    const moved = await moveBranch({ exec: runCommand, cleanup: runCommand, timedOut, cwd: repo, branch, commit: fix.markers, before: central, name: fix.markers });
    if (moved.kind !== "moved") throw new FactoryError("failed", `plans.finish: moving ${branch} to the markers commit ${fix.markers} of its fix wave ${slot.tag} failed: ${outputTail(moved.output)}`);
  }
  const title = `fix: ${fix.stop}`;
  const params = {
    repo: await primaryRepo(repo),
    tag: slot.tag,
    title,
    request: `Fix of a stop of plan ${plan.plan}'s landing on ${target}: approve once it is resolved; reject only for a blocker or major finding.`,
    plan: plan.plan,
    after: [slot.after],
    tasks: [{ key: "fix", title, request: fix.request }],
  };
  const context = { cwd: undefined, env: env ?? process.env, origin };
  const declared = await startInRelease(await currentFactoryRoot(), "waves.start", params, context, () => declareWave(params, context, WAVE_PLAN_STEPS));
  const reason = `plans.finish: ${branch} did not land on ${target}: ${fix.stop}; its fix wave ${slot.tag} owns it, the plan lands again once it is final`;
  await appendPlanEvent(plan.plan, { kind: "landing_failed", reason });
  return { plan: plan.plan, branch, target, commit: fix.markers ?? central, fixWave: { id: declared.wave.id, tag: slot.tag } };
}

/** A landing stop's fix: what its task does, the commit the central branch moves to first (none: it stays), its request. */
type LandingFix = { stop: string; markers: string | null; request: string };

const RESOLVE_MARKERS = "Resolve every conflict keeping what both sides meant, remove the markers, leave the rest as it is.";

/** The request's part on the conflicting files that hold markers, none for `factory.yaml` alone. */
function markedFilesText(files: readonly string[], isConfigConflicting: boolean, legend: string): string[] {
  const marked = isConfigConflicting ? files.filter((file) => file !== CONFIG_PATH) : files;
  return marked.length === 0 ? [] : [`The conflicting files, committed with their conflict markers (${legend}):\n${marked.map((file) => `- ${file}`).join("\n")}`];
}

/**
 * The plan's target `targetTip` merged into its central branch at `central` with the conflict markers left (`factory.yaml`
 * in conflict: the target's version whole), parents [central, target]; the files are those of the merge, else
 * `rebaseFiles` (a landing rebase that conflicted). A conflict in a protected file fails the landing.
 */
async function targetConflictFix(plan: PlanState, central: string, targetTip: string, rebaseFiles: readonly string[] = []): Promise<LandingFix> {
  const { repo, branch, target } = plan;
  const base = await git(runCommand, repo, ["merge-base", central, targetTip]);
  const merged = await mergeTrees(runCommand, repo, base, central, targetTip);
  const tree = await mergedTreeWithConfigOf(runCommand, repo, merged, targetTip);
  const untouchable = await protectedConflicts(repo, tree, merged.conflicts);
  if (untouchable.length > 0) {
    return failLanding(plan, `${CONFIG_PATH} protects ${untouchable.join(", ")}, so no fix wave may resolve the conflict: ${syncConflictText(plan, merged.conflicts)}`);
  }
  const files = merged.conflicts.length > 0 ? merged.conflicts : [...rebaseFiles];
  const isConfigConflicting = merged.conflicts.includes(CONFIG_PATH);
  const subject = `chore: ${target} merged into ${branch} with its conflict markers`;
  const markers = await git(runCommand, repo, ["commit-tree", "--no-gpg-sign", tree, "-p", central, "-p", targetTip, "-m", subject]);
  const request = [
    `Merging ${target} into the plan's central branch ${branch} conflicts. Your worktree is on the merge of ${target}'s tip ${targetTip.slice(0, 12)} into ${branch}'s ${central.slice(0, 12)}.`,
    ...markedFilesText(files, isConfigConflicting, `<<<<<<< is ${branch}, >>>>>>> is ${target}; a file one side deleted holds the other side's version`),
    ...(isConfigConflicting ? [await configConflictText(repo, { kept: { whose: `${target}'s`, commit: targetTip }, other: { whose: `${branch}'s`, commit: central }, mergeBase: base })] : []),
    `Commits of ${target} on them since ${branch} branched off:\n${await commitSubjects(runCommand, repo, base, targetTip, files)}`,
    `Commits of ${branch} on them:\n${await commitSubjects(runCommand, repo, base, central, files)}`,
    RESOLVE_MARKERS,
  ].join("\n\n");
  return { stop: `resolve the conflict of ${target} merged into ${branch}`, markers, request };
}

/**
 * The central worktree's uncommitted changes, kept as commit `kept` (`git stash create`: first parent the commit they
 * were made on) under `ref`, merged onto the synced central tip `synced` with the conflict markers left
 * (`factory.yaml` in conflict: the synced tip's version whole), one parent `synced`.
 */
async function worktreeConflictFix(plan: PlanState, synced: string, kept: string, ref: string, files: readonly string[]): Promise<LandingFix> {
  const { repo, branch, target, worktree } = plan;
  const madeOn = await git(runCommand, repo, ["rev-parse", `${kept}^1`]);
  const merged = await mergeTrees(runCommand, repo, madeOn, synced, kept);
  const tree = await mergedTreeWithConfigOf(runCommand, repo, merged, synced);
  const isConfigConflicting = merged.conflicts.includes(CONFIG_PATH);
  const subject = `chore: the uncommitted changes of ${worktree} on ${branch} with their conflict markers`;
  const markers = await git(runCommand, repo, ["commit-tree", "--no-gpg-sign", tree, "-p", synced, "-m", subject]);
  const conflicting = merged.conflicts.length > 0 ? merged.conflicts : files;
  const request = [
    `The plan's central worktree ${worktree} held uncommitted changes that conflict with ${branch} once ${target} was merged into it. They are kept as commit ${kept.slice(0, 12)} under ${ref}, the worktree was reset clean.`,
    `Your worktree is on ${branch}'s synced tip ${synced.slice(0, 12)} with those changes merged in.`,
    ...markedFilesText(conflicting, isConfigConflicting, `<<<<<<< is ${branch}, >>>>>>> is the uncommitted changes`),
    ...(isConfigConflicting ? [await configConflictText(repo, { kept: { whose: `${branch}'s`, commit: synced }, other: { whose: "the uncommitted", commit: kept }, mergeBase: madeOn })] : []),
    `${RESOLVE_MARKERS} A change the synced tip already covers is dropped.`,
  ].join("\n\n");
  return { stop: `resolve the uncommitted changes of ${worktree} on ${branch}`, markers, request };
}

/** The fix of a red gate on the central branch's tip `commit`: the central branch stays. */
function gateFailureFix(plan: PlanState, commit: string, failure: { step: string; tail: string; log: string }): LandingFix {
  const request = [
    `The merge gate \`${failure.step}\` fails on the plan's central branch ${plan.branch} at ${commit.slice(0, 12)}, so the plan cannot land on ${plan.target}. Its full output: ${failure.log}`,
    `The end of its output:\n\n${failure.tail}`,
    "Make the gate pass: fix the code it finds broken, not the gate.",
  ].join("\n\n");
  return { stop: `make the merge gate ${failure.step} pass on ${plan.branch}`, markers: null, request };
}

/** The ids of the plan's specifications of its repository that no merged wave of the plan serves. */
async function unservedSpecifications(plan: PlanState, waves: WaveFile[]): Promise<string[]> {
  const merged = waves.filter((wave) => wave.fold.stage === "merged");
  const served = new Set(merged.flatMap((wave) => wave.fold.specifications ?? []));
  return (await planSpecifications(plan.plan)).map((specification) => specification.id).filter((id) => !served.has(id));
}

/**
 * Appends the owner entries of the waves `covered` to the plan's owner notes, once per landing: the file's stamp from
 * before the append is kept in the landing's intent, so a file changed since tells that an interrupted call wrote them.
 */
async function appendOwnerNotesOnce(store: string, covered: readonly WaveFile[], landing: LandingIntent): Promise<void> {
  const stamp = fileStamp(ownerNotesPath(store));
  const isAppended = landing.ownerNotesStamp !== undefined && landing.ownerNotesStamp !== stamp;
  if (isAppended) return;
  await writeLandingIntent(store, { ...landing, ownerNotesStamp: stamp });
  await appendOwnerNotes(store, covered);
}

/**
 * After the landing's follow-up: the plan's report is rewritten, the owner entries of the waves this landing covers first are
 * appended to the plan's owner notes, the plan's card reaches the supervisor as a note on its last ended wave unless an
 * interrupted call noted it already, then the approval runs again.
 */
async function reportLanding(plan: PlanState, waves: WaveFile[], landed: LandingIntent, { env, origin, writePlanReport, planCard }: LandingCaller): Promise<void> {
  const wave = lastEndedWave(waves);
  const landing = `plan ${plan.plan} landed on ${plan.target} at ${landed.commit}`;
  // The plan landed already: a report or owner notes that cannot be written are told in the note, they do not fail the landing.
  const reportFailure = await writePlanReport(plan.plan).then(
    () => "",
    (error: unknown) => `; writing its report failed: ${errorText(error)}`,
  );
  const covered = waves.filter((candidate) => landed.newlyCovered.includes(candidate.declaration.id));
  const ownerNotes = await appendOwnerNotesOnce(plan.plan, covered, landed).then(
    () => ({ appended: covered.flatMap(waveOwnerNotes).length, failure: "" }),
    (error: unknown) => ({ appended: 0, failure: `; writing its owner notes failed: ${errorText(error)}` }),
  );
  const isNoted = waves.some(({ events }) => events.some((event) => event.kind === "note" && event.text.startsWith(landing)));
  if (wave !== undefined && !isNoted) {
    const scope = { waves: covered.map((candidate) => candidate.declaration.id), ownerNotes: ownerNotes.appended };
    const landingCard = await planCard(plan.plan, scope).catch((error: unknown) => card("plan", "quiet", landing, { text: `summary failed: ${errorText(error)}` }));
    const renderFailure = landed.renderError === null ? "" : `; ${landed.renderError}`;
    await noteToSupervisor(wave.declaration.id, `${landing}${renderFailure}${reportFailure}${ownerNotes.failure}`, null, "plan", landingCard);
  }
  try {
    await startApprovedPlan(plan.brainstormRepo, planNameOf(plan.plan), { origin, env });
  } catch (error) {
    const failure = `plan ${plan.plan} landed, but its approval did not start the waiting specifications: ${errorText(error)}`;
    if (wave === undefined) throw new FactoryError("failed", failure);
    await noteToSupervisor(wave.declaration.id, failure, null, "plan_failed");
  }
}

function landingFailure(plan: PlanState, result: Exclude<MergeResult, { kind: "merged" }>): string {
  switch (result.kind) {
    case "conflict":
      return syncConflictText(plan, result.files);
    case "gate_failed":
      return `the merge gate ${result.run.failing.argv.join(" ")} failed`;
    case "dirty":
      return "the central worktree holds uncommitted changes; commit or remove them";
    case "stale_notes":
      return `files with a stale note: ${result.files.join(", ")}`;
    case "conflict_markers":
      return `files holding conflict markers: ${result.files.join(", ")}`;
    case "failed":
      return `${result.merge.error}`;
  }
}
