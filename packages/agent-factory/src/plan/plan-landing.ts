/**
 * A plan's landing (`plans.finish`, `actions-plans.ts`): its central branch, synced with its target and proven green,
 * lands on the target through `landCentral` and `followLanding` of `central-worktree/`; a fresh landing writes the plan's report,
 * appends its owner notes (`owner-notes.ts`), notes its card and runs the approval again (`plan-approval.ts`).
 * - However a call ends, a landed store starts the plans due since (`plan-due.ts`), outside the landing's lock
 * - A landing the links of the plan's goals hold back (`requireUpstreamsHeld`, contract wave-links) is refused and
 *   records nothing: no wave of the plan can end it. The plan stage asks the same before it lands (`plan-stage.ts`)
 * - A plan whose record holds no commit message is refused before the target is synced or proven, which records nothing
 *   either; its supervisor is told once. The write of the message wakes the landing (`link-changes.ts`), or the due plans' sweep
 * - A conflict with the target gets the same fix wave a sync gives it (`plan-fix-waves.ts`), without limit: each comes
 *   from a new commit. Once the wave of a commit ended without resolving it, the same conflict fails the landing
 * - Any other stop (worktree changes that do not apply, red proof or merge gate) declares the plan's fix wave
 *   `<plan name>/fix-<n>` instead of failing (`declareFixWave`, its fix text and markers commit from
 *   `worktreeConflictFix`, `gateFailureFix`); past `PLAN_FIX_WAVES` of these it fails, on a tip a gate failed on without
 *   proving it again. The wave starts at once without a proof of the commit it repairs (`WaveInput.repairsTarget`). It is
 *   declared by the running code, not through `startInRelease`: `waves.start` takes no such wave
 * - A fix wave of worktree changes works by the `factory.yaml` of its markers commit, so that file never holds markers: the
 *   synced central tip's version stands there whole and the fix's request says so
 * - A conflict in a file `factory.yaml` protects fails the landing at once, central and its worktree untouched: no task
 *   could resolve it
 * - A landing whose move collides with uncommitted files of the target's checkout (the owner's) waits: nothing moved,
 *   nothing recorded, the files told once per central tip (`waitOnCheckout`); the ended wave's runner tries again
 * - What must follow a move of the target survives the process: the landing's intent (`LandingIntent`) is written right
 *   before the move and removed after its last step. While it stands with its commit on the target, the next call only
 *   finishes that landing (`finishLanding`): each step asks whether it happened. A step that throws ends the landing: it
 *   is told, not repeated. The due plans' sweep wakes a wave of the plan for it (`plan-due.ts`)
 * - A landing covers the waves it read, not those declared until it is recorded (`newlyCoveredWaves`)
 * - The report and the card lie above plan: `landPlanStore` (`views/plan-card.ts`) hands them down (`LandingCaller`)
 * - The target gets one commit per merged wave with a goal that this landing covers first; the changes of the others are
 *   in the goal commit before them (`goalShares`). `LandingIntent.goalCommits` says which commit holds which waves
 * - The landing records one changelog entry per merged wave it covers first (`CentralLanding.changelog`), naming that commit
 * - Each goal commit and the topmost one gets its record of who made it (`recordLandedCommits`, contract landed-commits);
 *   a failed write is told in the landing note
 * - A module map that could not be rendered into the landing commit is told in the landing note
 * - The central branch's proof and the central worktree's merge gates see the plan store's cross-repository
 *   dependencies (`storeDependencies`, linked by `linkDependencies`; contract dependency-checkouts)
 * - A landed plan is recognised by its branch's tip being the last landing's commit or its last parent (`holdsOnlyLanded`):
 *   the branch stays on its own last commit
 * - Consumes: `landCentral` (the landed commits) and `followLanding` of `central-worktree/`, `moveBranch` of the package
 *   `merge-queue` for a fix wave's markers commit
 * - Provides: `finishPlan`, one repository's landing of a plan, and `planCommitMessage`, the message of its commit
 */
import { mkdir, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { moveBranch } from "merge-queue";
import { card, type FactoryCard } from "../base/card.ts";
import { linkDependencies } from "../base/dependency-checkouts.ts";
import { recordLandedCommits, type LandedCommit } from "../base/landed-commits.ts";
import { loadTaskFiles, pathsMatching, type FactoryConfig } from "../base/config.ts";
import { CONFIG_PATH, git, isAncestor, mergedTreeWithConfigOf, mergeTrees } from "../base/git.ts";
import { withLock } from "../base/lock.ts";
import { isSandboxCall, runCommand, timedOut } from "../base/run.ts";
import { factoryHome } from "../base/home.ts";
import { errorText, FactoryError, fileStamp, outputTail } from "../base/util.ts";
import type { PlanState } from "../answers.ts";
import type { CommitMessage } from "../task/commitmsg.ts";
import type { RunnerEnv } from "../task/launch.ts";
import type { CleanLanding, LandingGoal } from "../task/landing-commit.ts";
import { type FailedGateRun, type MergeResult } from "../task/merge.ts";
import type { MergeIntentData } from "../task/state.ts";
import { failingProof, followLanding, landCentral, proofView, proveCentral, redProof, syncCentral, syncMoveError, targetMoved, tipOf, type CentralSync, type ProofView, type SyncConflict } from "../central-worktree/central.ts";
import { configConflictText, ProtectedConflictError } from "../wave/wave-fixes.ts";
import { servesGoals, upstreamsHolding, upstreamText } from "../wave-graph/upstreams.ts";
import { planUpstreams } from "../wave/wave-links.ts";
import { waveFinal, waveLanding, type WaveFile } from "../wave/wave-record.ts";
import { waveAuthors } from "../wave/wave-views.ts";
import { waveCommitMessage } from "../wave/wave-review.ts";
import { noteToSupervisor, planNameOf, storeDependencies } from "../wave/wave-store.ts";
import { declareWave } from "../wave/wave-declare.ts";
import { appendPlanEvent, clearLandingIntent, readPlanState, writeLandingIntent, type LandingIntent } from "./plan-state.ts";
import { declareConflictWave, fixWaveOrigin, fixWavesOf, withNextFixTag, type FixWave } from "./plan-fix-waves.ts";
import { isLandedWith, isPlanSetAside, landingLockPath, lastEndedWave, manualTargetMergeText, mergedGoals, newlyCoveredWaves, planCentral, planConflictOf, planRecordOf, planSpecifications, primaryRepo, syncConflictText, unfinishedLanding, WAVE_PLAN_STEPS, wavesOfPlan } from "./plan-store.ts";
import { startApprovedPlan } from "./plan-approval.ts";
import { landingCommitOf } from "./brainstorm.ts";
import { isNoted, missingMessageText, noteFailureOnce } from "./plan-notes.ts";
import { pokeDuePlans } from "./plan-due.ts";
import { landedCommits } from "./sync-facts.ts";
import { appendOwnerNotes, ownerNotesPath, waveOwnerNotes } from "./owner-notes.ts";

type ProofFailure = NonNullable<ProofView["failing"]>;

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
 * first (`proveCentral`). A central branch behind the target gets it merged in, which the merge gates then run on.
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
  fixWave?: FixWave;
}

async function isTipOnTarget({ repo, target }: PlanState, tip: string): Promise<boolean> {
  return isAncestor(runCommand, repo, tip, `refs/heads/${target}`);
}

/** Whether the branch's tip gained nothing since the plan's last landing: it is the landed commit or the branch's last commit then, which the factory's git shows as the landed commit's last parent. */
async function holdsOnlyLanded({ repo, landed }: PlanState, tip: string): Promise<boolean> {
  if (landed === null) return false;
  const [commit, ...parents] = (await git(runCommand, repo, ["rev-list", "--parents", "-n", "1", landed.commit])).split(" ");
  return tip === commit || tip === parents.at(-1);
}

/** The refusal of a landing whose plan has no commit message. */
export class MissingPlanMessageError extends FactoryError {
  constructor(message: string) {
    super("refused", message);
  }
}

/** The message of the plan's merge commit, the same in each of its repositories; throws `MissingPlanMessageError` while its record holds none. */
export async function planCommitMessage(plan: PlanState): Promise<CommitMessage> {
  const { record } = await planRecordOf(plan);
  const commit = landingCommitOf(record);
  if (commit === null) throw new MissingPlanMessageError(missingMessageText(planNameOf(plan.plan), record.id));
  return commit;
}

/** `planCommitMessage` for the plan's landing: that it is missing is told to the supervisor once, on the last ended one of `waves`. */
async function requireCommitMessage(plan: PlanState, waves: WaveFile[]): Promise<CommitMessage> {
  try {
    return await planCommitMessage(plan);
  } catch (error) {
    if (error instanceof MissingPlanMessageError) await noteFailureOnce(waves, error.message);
    throw error;
  }
}

/**
 * The merged `waves` in the order their merges lie on the plan's branch, whose tip `tip` holds the target's tip `onto`.
 * The recorded time decides only where git does not tell: a merge that an ended runner left unrecorded gets a later one.
 */
async function inMergeOrder(repo: string, { onto, tip }: { onto: string; tip: string }, waves: readonly WaveFile[]): Promise<WaveFile[]> {
  const history = (await git(runCommand, repo, ["rev-list", "--reverse", "--topo-order", `${onto}..${tip}`])).split("\n");
  const position = ({ fold }: WaveFile): number => history.indexOf(fold.merge?.to ?? "");
  const mergedAt = ({ fold }: WaveFile): string => fold.merge?.at ?? "";
  const byTime = waves.toSorted((left, right) => mergedAt(left).localeCompare(mergedAt(right)));
  return byTime.toSorted((left, right) => position(left) - position(right));
}

/**
 * The waves whose change each goal commit holds, from `waves` in merge order: the goal's own wave first, then those without
 * a goal that merged before the next goal. The first goal's holds also those ahead of it.
 */
function goalShares(waves: readonly WaveFile[]): WaveFile[][] {
  const shares: WaveFile[][] = [];
  const aheadOfGoals: WaveFile[] = [];
  for (const wave of waves) {
    if (servesGoals(wave.fold)) shares.push(shares.length === 0 ? [wave, ...aheadOfGoals] : [wave]);
    else (shares.at(-1) ?? aheadOfGoals).push(wave);
  }
  return shares;
}

/** The goals of a clean landing from their `shares`; each ends where the next goal's wave merged. */
function landingGoals(shares: readonly WaveFile[][]): Promise<LandingGoal[]> {
  return Promise.all(
    shares.map(async ([wave], index) => {
      const nextWave = shares[index + 1]?.[0];
      // A wave turns merged together with the record of its merge.
      return { message: await waveCommitMessage(wave.fold), lastCommit: nextWave === undefined ? null : nextWave.fold.merge!.from };
    }),
  );
}

const idsOf = (waves: readonly WaveFile[]): string[] => waves.map((wave) => wave.declaration.id);

const goalsOf = (waves: readonly WaveFile[]): string[] => [...new Set(waves.flatMap((wave) => wave.fold.specifications ?? []))];

/**
 * The commits the wave's merge brought to the plan's branch that the target lacked at `onto`, oldest first, without
 * merges. A wave linked to another plan's goal also brought that goal's commits, which landed before.
 */
async function originalsOf(repo: string, onto: string, { fold }: WaveFile): Promise<string[]> {
  if (fold.merge === null) return [];
  const log = await git(runCommand, repo, ["rev-list", "--reverse", "--topo-order", "--no-merges", `${fold.merge.from}..${fold.merge.to}`, `^${onto}`]);
  return log.split("\n").filter((commit) => commit !== "");
}

/** The records of a landing's goal commits and of its topmost commit, of kind `plan` (contract landed-commits). */
async function landedCommitRecords(plan: PlanState, waves: readonly WaveFile[], { commit, newlyCovered, goalCommits = [] }: LandingIntent): Promise<Omit<LandedCommit, "at">[]> {
  const covered = waves.filter((wave) => wave.fold.stage === "merged" && newlyCovered.includes(wave.declaration.id));
  // The factory's git shows the branch that landed as the commit's last parent, so this range holds the waves' merges.
  const onto = `${commit}^1`;
  const landedWaves = await inMergeOrder(plan.repo, { onto, tip: commit }, covered);
  const landing = { repo: await primaryRepo(plan.repo), target: plan.target, plan: plan.plan };
  const goalRecords = goalCommits.map(async (goal): Promise<Omit<LandedCommit, "at">> => {
    const share = goal.waves.map((id) => landedWaves.find((wave) => wave.declaration.id === id)!);
    const inOrder = landedWaves.filter((wave) => share.includes(wave));
    const authors = await Promise.all(share.map(waveAuthors));
    const orchestrator = authors.find((author) => author.orchestrator !== null)?.orchestrator ?? null;
    const coders = authors.flatMap((author) => author.coders);
    const originals = (await Promise.all(inOrder.map((wave) => originalsOf(plan.repo, onto, wave)))).flat();
    return { ...landing, commit: goal.commit, kind: "goal", waves: goal.waves, goals: goalsOf(share), orchestrator, coders, originals };
  });
  const planRecord: Omit<LandedCommit, "at"> = { ...landing, commit, kind: "plan", waves: idsOf(landedWaves), goals: goalsOf(landedWaves), orchestrator: null, coders: [], originals: [] };
  return [...(await Promise.all(goalRecords)), planRecord];
}

/** How many fix waves a plan's landing stops declare, those for conflicts with the target not counted; past it a stop fails the landing. */
export const PLAN_FIX_WAVES = 3;

/** The next fix wave of a landing stop: the number `n` its files are kept under. */
type FixSlot = { n: number };

/** The slot of the plan's next landing stop; null past `PLAN_FIX_WAVES` or without a merged wave, whose work it would repair. */
function nextFixSlot(plan: PlanState, waves: WaveFile[]): FixSlot | null {
  const fixWaves = fixWavesOf(plan, waves);
  const isLimitReached = fixWaves.filter(({ fold }) => planConflictOf(fold) === null).length >= PLAN_FIX_WAVES;
  const hasMergedWave = waves.some(({ fold }) => fold.stage === "merged");
  return isLimitReached || !hasMergedWave ? null : { n: fixWaves.length + 1 };
}

/** A landing that did not land and declared no fix wave: recorded, then thrown. */
async function failLanding(plan: PlanState, why: string): Promise<never> {
  const reason = `plans.finish: ${plan.branch} did not land on ${plan.target}: ${why}`;
  await appendPlanEvent(plan.plan, { kind: "landing_failed", reason });
  throw new FactoryError("failed", reason);
}

/** Throws `refused`, naming the waves, while links of the plan's goals hold its landing back. */
async function requireUpstreamsHeld(plan: PlanState): Promise<void> {
  const holding = upstreamsHolding("land", await planUpstreams(plan));
  if (holding.length === 0) return;
  const awaited = holding.map(upstreamText).join("; ");
  throw new FactoryError("refused", `plans.finish: ${plan.plan} cannot land on ${plan.target} before what its goals link to: ${awaited}. It lands by itself after that; to land it without, remove the link`);
}

/**
 * Finishes an interrupted landing and nothing else, whatever waves came since; a sandbox call only answers its commit.
 * `alreadyLanded` when the target holds the central tip: an earlier caller landed it, nothing runs again. Else the
 * target is synced into the central branch first (`syncCentral`). `proof` (with the synced `commit`) while that
 * tip's proof runs: its runner pokes the plan's last wave when it ends, whose runner lands the plan then.
 * - A conflict with the target answers its `fixWave` (`stopOnConflict`); any other stop (worktree changes that do not
 *   apply, a red proof or merge gate) declares one (`declareFixWave`), past `PLAN_FIX_WAVES` it fails the landing. A
 *   conflict in a protected file fails it too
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
  if (await isPlanSetAside(plan)) throw new FactoryError("refused", `plans.finish: ${plan.plan} was stopped or deleted: approve the plan again to go on`);
  const open = waves.filter((wave) => !waveFinal(wave.fold.stage)).map((wave) => wave.declaration.tag);
  if (open.length > 0) throw new FactoryError("refused", `plans.finish: the waves ${open.join(", ")} are not merged or cancelled; wait for them or cancel them`);
  const unserved = await unservedSpecifications(plan, waves);
  if (unserved.length > 0) {
    const reason = `plans.finish: the specifications ${unserved.join(", ")} of ${plan.plan} have no merged wave; merge a wave serving each or remove it from the plan`;
    await appendPlanEvent(plan.plan, { kind: "landing_failed", reason });
    throw new FactoryError("refused", reason);
  }
  if (!isLandedWith(plan, waves)) await requireUpstreamsHeld(plan);

  const { target } = plan;
  const landedTip = await git(runCommand, plan.repo, ["rev-parse", `refs/heads/${plan.branch}`]);
  if (await isTipOnTarget(plan, landedTip)) {
    const commit = (await holdsOnlyLanded(plan, landedTip)) ? plan.landed!.commit : landedTip;
    // A wave declared after the landing that brought no commit (cancelled) leaves the tip landed: the plan is landed again.
    // Judged from the waves checked above: a wave declared since is still open, the landing must not cover it.
    if (!isLandedWith(plan, waves)) {
      // The new event covers every wave read above: their owner notes are written first.
      await appendOwnerNotes(plan.plan, newlyCoveredWaves(plan, waves));
      // Another commit than the last landing's came from outside, e.g. by a sync at a wave's start: no gates ran on it here.
      const foundOnTarget = plan.landed?.commit === commit ? plan.landed.foundOnTarget : true;
      await appendPlanEvent(plan.plan, { kind: "landed", target, commit, wavesReadAt, foundOnTarget });
      await targetMoved(plan.repo, target);
    }
    return { plan: plan.plan, branch: plan.branch, target, commit, alreadyLanded: true };
  }
  const message = await requireCommitMessage(plan, waves);
  const slot = nextFixSlot(plan, waves);
  const central = planCentral(plan);
  const sync = await syncCentral(central);
  if (sync.conflicts.length > 0) return stopOnConflict(plan, sync.conflicts[0], caller);
  if (sync.refusedMove !== undefined) {
    if (slot === null) throw syncMoveError(central, sync.refusedMove.output);
    return declareFixWave(plan, slot, await worktreeChangesFix(plan, slot, sync.refusedMove), caller);
  }
  const { tip } = sync;
  const red = (await redProof(plan.repo, tip))?.failing;
  const isProvenAgain = red?.cause === "environment" && slot === null;
  if (red && !isProvenAgain) return stopOnRedProof(plan, slot, tip, red, caller);
  // Without an origin: a failing proof is the fix wave's to handle, not a supervisor notice.
  const dependencies = { plan: planNameOf(plan.plan), dependencies: await storeDependencies(plan.plan) };
  const proofId = await proveCentral(plan.repo, plan.branch, tip, null, env ?? process.env, { dependencies, ...landedCommits });
  // Recorded, so the failing re-proof's poke finds this plan end handled (`landFinishedPlan`) and lands nothing again.
  if (red && proofId !== null) return failLanding(plan, `${redProofText(plan, tip, red)}; proof ${proofId.slice(0, 8)} proves it again, plans.finish lands it once it passes`);
  const proof = proofId === null ? null : await proofView(proofId);
  // A proof that ended red since the look above.
  if (proof?.failing) return stopOnRedProof(plan, slot, tip, proof.failing, caller);
  if (proof?.state === "running") {
    const failed = (await failingProof(plan.repo, tip))?.failing;
    if (failed) {
      const proving = `proof ${proof.id.slice(0, 8)} proves it again and the plan lands by itself once it passes`;
      throw new FactoryError("failed", `plans.finish: ${redProofText(plan, tip, failed)}; ${proving}`);
    }
    return { plan: plan.plan, branch: plan.branch, target, commit: tip, proof: proof.id };
  }

  await linkDependencies(plan.worktree, dependencies.plan, dependencies.dependencies);
  const { config } = await loadTaskFiles(runCommand, plan.worktree, tip);
  // Synced, the central branch holds the target: its base is the target's tip.
  const base = await git(runCommand, plan.repo, ["merge-base", tip, `refs/heads/${target}`]);
  const recordAs = { kind: "plan", wave: null, plan: plan.plan, task: null } as const;
  let renderError: string | null = null;
  const renderFailed = (reason: string) => {
    renderError = reason;
  };
  const newlyCovered = newlyCoveredWaves(plan, waves);
  const merged = newlyCovered.filter((wave) => wave.fold.stage === "merged");
  const landedWaves = await inMergeOrder(plan.repo, { onto: base, tip }, merged);
  const shares = goalShares(landedWaves);
  const changelog = shares.length === 0 ? landedWaves.map(waveLanding) : landedWaves.map((wave) => ({ ...waveLanding(wave), goal: shares.findIndex((share) => share.includes(wave)) }));
  const clean: CleanLanding = { message, goals: await landingGoals(shares) };
  let goalCommits: NonNullable<LandingIntent["goalCommits"]> = [];
  const intentFor = (commit: string): LandingIntent => ({ commit, wavesReadAt, newlyCovered: idsOf(newlyCovered), goalCommits, renderError });
  const beforeMove = (move: MergeIntentData) => {
    goalCommits = (move.goalCommits ?? []).map((commit, index) => ({ commit, waves: idsOf(shares[index]) }));
    return writeLandingIntent(plan.plan, intentFor(move.commit));
  };
  const { result } = await landCentral(central, { base, config, recordAs, clean, provenCommit: tip, changelog, renderFailed, beforeMove });
  if (result.kind !== "merged") await clearLandingIntent(plan.plan);
  if (result.kind === "failed" && result.checkoutCollides !== undefined) return waitOnCheckout(plan, waves, tip, result.checkoutCollides);
  if (result.kind === "conflict") return stopOnConflict(plan, { from: { kind: "target" }, commit: await tipOf(plan.repo, target), files: result.files }, caller);
  if (result.kind === "gate_failed" && slot !== null) return declareFixWave(plan, slot, gateFailureFix(plan, tip, await gateFailure(plan, slot, result.run.failing)), caller);
  if (result.kind !== "merged") return failLanding(plan, landingFailure(result));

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
  // Before the follow-up, whose failure would end the landing without them.
  const recordFailure = await landedCommitRecords(plan, waves, landing)
    .then(recordLandedCommits)
    .then(
      () => "",
      (error: unknown) => `; recording who made its commits failed: ${errorText(error)}`,
    );
  try {
    const push = await followLanding(planCentral(plan), commit, { config, env: env ?? process.env, plan: plan.plan, origin }).catch((error: unknown) => {
      throw new FactoryError("failed", `plans.finish: ${errorText(error)}`);
    });
    await reportLanding(plan, waves, landing, recordFailure, caller);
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
  const advice = [
    `: the uncommitted changes of ${target}'s checkout (in ${await primaryRepo(plan.repo)} or a worktree of it) collide with it on ${files.join(", ")}; nothing moved, the checkout is as it was.`,
    "If a factory record of yours (a task, wave or plan) names these files, commit or remove the changes yourself; else they are the owner's: ask the owner to commit, stash or drop them.",
    "The plan lands by itself once they are gone.",
  ].join(" ");
  await noteFailureOnce(waves, waiting, advice);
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
  const synced = await mergeTrees(runCommand, repo, null, central, targetTip);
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

/** Why a landing stops on the central tip `tip` whose last proof is red. */
function redProofText({ branch }: PlanState, tip: string, { step, tail, log }: ProofFailure): string {
  return `the last proof of ${branch} at ${tip} failed at ${step}: ${tail} (full output ${log})`;
}

/** Hands the red proof of the central tip `tip` to a fix wave; without a slot it fails the landing, which proves nothing again. */
async function stopOnRedProof(plan: PlanState, slot: FixSlot | null, tip: string, red: ProofFailure, caller: LandingCaller): Promise<PlanLanding> {
  if (slot !== null) return declareFixWave(plan, slot, gateFailureFix(plan, tip, red), caller);
  return failLanding(plan, `${redProofText(plan, tip, red)}; gates.prove of branch ${plan.branch} in ${plan.repo} proves it again, plans.finish lands it once it passes`);
}

/** Hands a conflict with the target to its fix wave (`declareConflictWave`); one that gets none fails the landing. */
async function stopOnConflict(plan: PlanState, conflict: SyncConflict, { env, origin }: LandingCaller): Promise<PlanLanding> {
  const conflictText = syncConflictText(plan, conflict.files);
  let fixWave: FixWave | null;
  try {
    fixWave = await declareConflictWave(plan, conflict, { env: env ?? process.env, origin });
  } catch (error) {
    if (!(error instanceof ProtectedConflictError)) throw error;
    return failLanding(plan, `${CONFIG_PATH} protects ${error.files.join(", ")}, so no fix wave may resolve the conflict: ${conflictText}`);
  }
  if (fixWave === null) return failLanding(plan, conflictText);
  return handToFixWave(plan, `resolve the conflict of ${plan.target} merged into ${plan.branch}`, fixWave);
}

/** Records the stop as a `landing_failed` naming its fix wave, so that this end of the plan counts as handled; answers `fixWave`. */
async function handToFixWave(plan: PlanState, stop: string, fixWave: FixWave): Promise<PlanLanding> {
  const { branch, target } = plan;
  const reason = `plans.finish: ${branch} did not land on ${target}: ${stop}; its fix wave ${fixWave.tag} owns it, the plan lands again once it is final`;
  await appendPlanEvent(plan.plan, { kind: "landing_failed", reason });
  return { plan: plan.plan, branch, target, commit: await tipOf(plan.repo, branch), fixWave };
}

/**
 * Declares the plan's next fix wave for a landing stop: the central branch moves to the fix's markers commit first
 * (guarded `moveBranch`), then a wave with one task `fix` starts on it at once (no sync, no proof: the tip is known not to hold),
 * reporting to the plan's supervisor (`fixWaveOrigin`). Answers `fixWave`.
 */
async function declareFixWave(plan: PlanState, slot: FixSlot, fix: LandingFix, caller: LandingCaller): Promise<PlanLanding> {
  const fixWave = await withNextFixTag(plan, (tag) => startFixWave(plan, tag, fix, caller));
  return handToFixWave(plan, fix.stop, fixWave);
}

async function startFixWave(plan: PlanState, tag: string, fix: LandingFix, { env, origin }: LandingCaller): Promise<FixWave> {
  const { repo, branch, target } = plan;
  if (fix.markers !== null) {
    const central = await tipOf(repo, branch);
    const moved = await moveBranch({ exec: runCommand, cleanup: runCommand, timedOut, cwd: repo, branch, commit: fix.markers, before: central, name: fix.markers });
    if (moved.kind !== "moved") throw new FactoryError("failed", `plans.finish: moving ${branch} to the markers commit ${fix.markers} of its fix wave ${tag} failed: ${outputTail(moved.output)}`);
  }
  const params = {
    repo: await primaryRepo(repo),
    tag,
    title: fix.title,
    request: `Fix of a stop of plan ${plan.plan}'s landing on ${target}: approve once it is resolved; reject only for a critical or high finding.`,
    plan: plan.plan,
    repairsTarget: true,
    tasks: [{ key: "fix", title: fix.taskName, request: fix.request }],
  };
  const context = { cwd: undefined, env: env ?? process.env, origin: await fixWaveOrigin(plan, origin) };
  const { wave } = await declareWave(params, context, WAVE_PLAN_STEPS);
  return { id: wave.id, tag };
}

/** A landing stop's fix: the title of its wave's commit, the display name of its task, what the plan's log says it does, the commit the central branch moves to first (none: it stays), its request. */
type LandingFix = { title: string; taskName: string; stop: string; markers: string | null; request: string };

const RESOLVE_MARKERS = "Resolve every conflict keeping what both sides meant, remove the markers, leave the rest as it is.";

/** The request's part on the conflicting files that hold markers, none for `factory.yaml` alone. */
function markedFilesText(files: readonly string[], isConfigConflicting: boolean, legend: string): string[] {
  const marked = isConfigConflicting ? files.filter((file) => file !== CONFIG_PATH) : files;
  return marked.length === 0 ? [] : [`The conflicting files, committed with their conflict markers (${legend}):\n${marked.map((file) => `- ${file}`).join("\n")}`];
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
  const subject = "chore: keep uncommitted worktree changes with their conflict markers";
  const markers = await git(runCommand, repo, ["commit-tree", "--no-gpg-sign", tree, "-p", synced, "-m", subject]);
  const conflicting = merged.conflicts.length > 0 ? merged.conflicts : files;
  const request = [
    `The plan's central worktree ${worktree} held uncommitted changes that conflict with ${branch} once ${target} was merged into it. They are kept as commit ${kept.slice(0, 12)} under ${ref}, the worktree was reset clean.`,
    `Your worktree is on ${branch}'s synced tip ${synced.slice(0, 12)} with those changes merged in.`,
    ...markedFilesText(conflicting, isConfigConflicting, `<<<<<<< is ${branch}, >>>>>>> is the uncommitted changes`),
    ...(isConfigConflicting ? [await configConflictText(repo, { kept: { whose: `${branch}'s`, commit: synced }, other: { whose: "the uncommitted", commit: kept }, mergeBase: madeOn })] : []),
    `${RESOLVE_MARKERS} A change the synced tip already covers is dropped.`,
  ].join("\n\n");
  return {
    title: "fix: merge uncommitted worktree changes and resolve their conflicts",
    taskName: "Merge the uncommitted worktree changes",
    stop: `resolve the uncommitted changes of ${worktree} on ${branch}`,
    markers,
    request,
  };
}

/** The fix of a red gate on the central branch's tip `commit`: the central branch stays. */
function gateFailureFix(plan: PlanState, commit: string, failure: { step: string; tail: string; log: string }): LandingFix {
  const request = [
    `The merge gate \`${failure.step}\` fails on the plan's central branch ${plan.branch} at ${commit.slice(0, 12)}, so the plan cannot land on ${plan.target}. Its full output: ${failure.log}`,
    `The end of its output:\n\n${failure.tail}`,
    "Make the gate pass: fix the code it finds broken, not the gate.",
  ].join("\n\n");
  return {
    title: "fix: make the merge checks pass again",
    taskName: "Make the merge checks pass",
    stop: `make the merge gate ${failure.step} pass on ${plan.branch}`,
    markers: null,
    request,
  };
}

/** The ids of the plan's specifications of its repository that no merged wave of the plan serves. */
async function unservedSpecifications(plan: PlanState, waves: WaveFile[]): Promise<string[]> {
  const served = mergedGoals(waves.map((wave) => wave.fold));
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
async function reportLanding(plan: PlanState, waves: WaveFile[], landed: LandingIntent, recordFailure: string, { env, origin, writePlanReport, planCard }: LandingCaller): Promise<void> {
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
  if (wave !== undefined && !isNoted(waves, { by: "plan", beginning: landing })) {
    const scope = { waves: covered.map((candidate) => candidate.declaration.id), ownerNotes: ownerNotes.appended };
    const landingCard = await planCard(plan.plan, scope).catch((error: unknown) => card("plan", "quiet", landing, { text: `summary failed: ${errorText(error)}` }));
    const renderFailure = landed.renderError === null ? "" : `; ${landed.renderError}`;
    await noteToSupervisor(wave.declaration.id, `${landing}${renderFailure}${recordFailure}${reportFailure}${ownerNotes.failure}`, null, "plan", landingCard);
  }
  try {
    await startApprovedPlan(plan.brainstormRepo, planNameOf(plan.plan), { origin, env });
  } catch (error) {
    const failure = `plan ${plan.plan} landed, but its approval did not start the waiting specifications: ${errorText(error)}`;
    if (wave === undefined) throw new FactoryError("failed", failure);
    await noteToSupervisor(wave.declaration.id, failure, null, "plan_failed");
  }
}

function landingFailure(result: Exclude<MergeResult, { kind: "merged" | "conflict" }>): string {
  switch (result.kind) {
    case "gate_failed":
      return `the merge gate ${result.run.failing.argv.join(" ")} failed`;
    case "dirty":
      return "the central worktree holds uncommitted changes; commit or remove them";
    case "conflict_markers":
      return `files holding conflict markers: ${result.files.join(", ")}`;
    case "failed":
      return `${result.merge.error}`;
  }
}
