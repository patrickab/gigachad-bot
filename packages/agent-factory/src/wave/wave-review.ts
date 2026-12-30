/**
 * The wave runner's stages reviewing and merging: the wave review, its gates and suites, the landing (`waveCentral` says in which form).
 * The runner entry hands down the plan's steps (plan/ lies above wave): the recording of a merged wave's points in its
 * plan (`RecordPoints`) and the closing minors task of a plan's last wave (`ClosingMinorsTask`, contract minors-carry).
 * - The review and the merge bring the target into the wave's central branch by the one rule of `integrateTarget` (`prepare-branch.ts`):
 *   the target is merged in, the branch never rebased, since other branches hold its commits
 * - Neither goes on while an upstream holds the merge back (`waveUpstreams`, read for the look), a conflict is open or the branch lacks a source's last
 *   commit (`upstreamHold`): the wave builds again until that is settled. A moved target alone never sends it back
 * - The review sees the wave's own change alone (`ownChangeBase`): not what its target, its sources and the commits of its
 *   merged conflict tasks brought, but how the wave resolved them. What it holds of a wave it no longer links to is its own
 * - The final review (fit pass) runs for a wave given two or more tasks, with a task no reviewer judged (the default,
 *   without `review: true`), or whose UI check is due (`isUiCheckDue`: the
 *   central branch's `review_preview` and its change against the target); its `review` event records its UI checks
 * - A final review after an approved one judges only the wave's own change since the approved commit (`changeSinceApproval`);
 *   without such a change the approval holds for the new tip and no reviewer runs. A changed contract makes it whole again
 * - A rejection with a disputed finding is recorded alone: the runner's next look has the orchestrator rule on it, then
 *   decides (`rejectedFit`). One whose rejecting findings were all waived is an approval here (`isApproved`)
 * - The suite runs after the approval, once, never before a review
 * - The wave holds no pi-slot while its reviewer runs: the review folder is released before and taken again for the
 *   suite, which runs only while the branch's tip is still the reviewed commit
 * - A wave with its closing minors task passes `reviewing` with its target brought in and `merge_gates` only: no second closing
 *   task, and a final review only when a task no reviewer judged came after the last approval (a conflict or fix task)
 * - The commit a landing is about to move the target to is kept in the wave's home (`landingCommitPath`), a file of its own
 *   since an older release would refuse a log with an event it does not know
 * - The one commit of a wave without a plan gets its record of who made it (contract landed-commits) before the `merge`
 *   event, so that a runner finishing an interrupted landing writes it too
 * - A merge first looks for a landing a dead runner already made. When that look fails the wave blocks (`infra`): going
 *   on would bring the landed target into the branch and land it a second time
 * - A wave lands with the message of `waveCommitMessage`. One with a goal whose orchestrator gave none blocks before its merge starts
 * - What follows a landing (`followWaveLanding`) is the runner's next step after the `merge` event, never part of the merge
 * - Its suite and merge gates are recorded as `landing` gate facts; a landing records one `landing` span from right before
 *   the target's move, after every gate, to the merged result (contract run-facts); a landing found done on resume none
 */
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { isRejecting, SEVERITIES, type Finding } from "agent-definitions/contracts";
import { loadTaskFiles, type FactoryConfig } from "../base/config.ts";
import { isUiCheckDue } from "./review-preview.ts";
import { git, isAncestor, isCommitPresent, treeDiff, worktreeChanges } from "../base/git.ts";
import { sessionEntries } from "../agents/agent-runs.ts";
import { cleanUpCentral, followLanding, landCentral, ownChangeBase, ownChangeBaseSince, recordedTargetGate, tipOf, type CentralBranch, type CentralSource, type SyncConflict } from "../central-worktree/central.ts";
import type { CommitMessage } from "../task/commitmsg.ts";
import { failingTests, innerReruns, runGates } from "../task/gates.ts";
import { storedHandOver } from "../task/hand-over-text.ts";
import type { GateData, GateStep } from "../answers.ts";
import { ownSubjects } from "../task/landing-commit.ts";
import type { FailedGateRun } from "../task/merge.ts";
import { integrateTarget, type MergedTask } from "../task/prepare-branch.ts";
import { lookWave, waveAuthors, waveTaskViews } from "./wave-views.ts";
import { findingsToRuleOn, isApproved, rulingsOnStanding, standingFindings } from "./finding-rulings.ts";
import { conflictTask, ProtectedConflictError, REVIEWER_FIX_CAP, reviewerFixEvents } from "./wave-fixes.ts";
import { openConflict } from "./wave-tasks.ts";
import { upstreamsHolding } from "../wave-graph/upstreams.ts";
import type { WaveUpstream } from "./wave-links.ts";
import { centralWithSources } from "./wave-queue.ts";
import { conflictLabel, mergeSources } from "./wave-sync.ts";
import { isWaveMerge } from "./wave-proof-gate.ts";
import { contractsSection, fitFix, judgedReviews, reviewFit, settlementRecord, type SinceApproval } from "./review-each.ts";
import { CONFLICT_TASKS } from "../task/state.ts";
import { errorText, FactoryError, ifMissing, NO_USAGE, oneLine, writeAtomic } from "../base/util.ts";
import { recordLandedCommits } from "../base/landed-commits.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { givenTaskCount, hasClosingMinorsTask, landingCommitOf, waveCentral, waveLanding, type NewWaveEvent, type WaveEvent, type WaveFinalReview, type WaveFold } from "./wave-record.ts";
import { waveDir, appendWaveEvents, noteToSupervisor, readWave } from "./wave-store.ts";
import { testFiles } from "../task/task-shape.ts";
import type { PointsSummary, TaskView, WaveDeclaration, WaveMerge, WaveReason, WaveView } from "../answers.ts";
import { runner, stopping, log, type StageChoice, type Chooser, choice, targetConfig, holdReviewSlot, releaseReviewSlot, reviewEachDeps } from "./wave-process.ts";

/** The wave as a `Task` for the pure steps: its branch merges into its target, its request is the reviewer's. */
function waveTask(declaration: WaveFold): MergedTask {
  return {
    title: declaration.title,
    request: declaration.request ?? "",
    settings: { branch: declaration.target, maxRounds: 1 },
    branch: declaration.branch,
    mainBranch: declaration.target,
    baseSha: declaration.base,
  };
}

/** How many paths a `dirty` detail names. */
const DIRTY_PATHS_SHOWN = 20;

/** Why the worktree at `root` is dirty: what it holds besides its commit (`git status` paths); `pathFree` names it. */
async function dirtyDetail(root: string): Promise<string> {
  const status = await runner.cleanup(["git", "status", "--porcelain", "--untracked-files=normal"], { cwd: root, maxStdoutChars: 100_000 });
  const paths = status.stdout
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => line.slice(3));
  const shown = paths.slice(0, DIRTY_PATHS_SHOWN).join(", ") + (paths.length > DIRTY_PATHS_SHOWN ? ` and ${paths.length - DIRTY_PATHS_SHOWN} more` : "");
  return `${root} holds what its commit does not (${shown || "unknown paths"}): commit or remove it there, then waves.retry`;
}

/** Why a gate step failed, for the stage's detail (its output tail is in the `gate` event). */
function gateDetail(step: GateStep): string {
  const how = step.killed ? "was killed" : `exited ${step.exitCode}`;
  return `the gate ${step.argv.join(" ")} ${how}`;
}

/** One `gate` event of a run of steps; `commit`: the tree a suite ran on. */
function gateEvent(phase: "review" | "merge", steps: readonly GateStep[], commit: string | null = null): NewWaveEvent {
  return { kind: "gate", phase, steps: [...steps], ...(commit === null ? {} : { commit }) };
}

/** The whole output of the wave's last failed suite: the gate event holds only its tail. */
function suiteOutputPath(id: string): string {
  return join(waveDir(id), "suite-output.log");
}

/** A failed suite blocks the wave `gates` (or `infra`); its whole output is kept for the ruling on it. */
async function suiteFailed(fold: WaveFold, run: FailedGateRun, gate: NewWaveEvent[]): Promise<Chooser> {
  const { failing, verdict } = run;
  await writeFile(suiteOutputPath(fold.id), failing.output);
  const reason: WaveReason = verdict === "infra" ? "infra" : "gates";
  return choice("blocked", reason, gateDetail(failing), gate);
}

/** The ruling detail on failed suites: how it failed, the failing tests' names, the file with the whole output. */
export async function suiteRulingDetail(fold: WaveFold): Promise<string> {
  const path = suiteOutputPath(fold.id);
  const output = await ifMissing(readFile(path, "utf8"), "");
  const names = [...new Set([...innerReruns(output).failing, ...failingTests(output)])];
  const failing = names.length === 0 ? [] : ["Failing tests:", ...names.map((name) => `- ${name}`)];
  return [fold.detail ?? "", ...failing, path].join("\n");
}

const MIN_TASKS_FOR_FIT_PASS = 2;

/**
 * Whether the wave gets its final review: holding a change no reviewer judged, given enough tasks (the factory's fix,
 * conflict and minors tasks do not count) or due for its UI check. Past its closing minors task only for a task that
 * passed unreviewed since the last approving final review.
 */
function isFitPassWanted(fold: WaveFold, isUiCheckWanted: boolean): boolean {
  if (hasClosingMinorsTask(fold)) {
    const approvedAt = fold.reviews.findLast(isApproved)?.at ?? "";
    return fold.taskPasses.some((pass) => pass.at > approvedAt);
  }
  return isUiCheckWanted || fold.taskPasses.length > 0 || givenTaskCount(fold) >= MIN_TASKS_FOR_FIT_PASS;
}

/**
 * What the wave's last final review, an approval, left to judge at `tip`: the wave's own change since. Null when the
 * whole change is to be judged: no approval, one after which a contract changed (`contractsHash`), one that is no
 * longer in the branch's history, or one after which a conflict was resolved that no diff shows (`ownChangeBaseSince`).
 */
async function changeSinceApproval(fold: WaveFold, central: CentralBranch, tip: string, contractsHash: string | null): Promise<SinceApproval | null> {
  const approval = judgedReviews(fold.reviews).at(-1);
  if (approval === undefined || !isApproved(approval) || approval.commit === undefined || approval.contracts !== contractsHash) return null;
  const { commit } = approval;
  if (!(await isAncestor(runner.run, fold.repo, commit, tip))) return null;
  const base = await ownChangeBaseSince(central, commit);
  if (base === null) return null;
  const tree = await git(runner.run, fold.repo, ["rev-parse", `${tip}^{tree}`]);
  return { approval: { ...approval, commit }, diff: await treeDiff(runner.run, fold.repo, base, tree) };
}

type FinalReviewEvent = { kind: "review" } & Omit<WaveFinalReview, "at">;

/** The `review` event that lets `approval` hold for `tip` too, whose own change is the approved one: no reviewer ran. */
function approvedAgain(approval: SinceApproval["approval"], round: number, tip: string): FinalReviewEvent {
  const { contracts, sessionId, agent, status } = approval;
  return { kind: "review", round, scope: "unchanged", commit: tip, contracts, sessionId, agent, verdict: "approved", status, findings: standingFindings(approval), usage: NO_USAGE, wallMs: 0 };
}

/**
 * The closing minors task of the wave, its plan's last wave about to merge: the task's key and the events adding it;
 * null when its plan wants none. Built from the wave as it stands, without its log lock; `pending`: the events the
 * stage choice appends with it (the approving `review`), whose medium findings the task includes.
 */
export type ClosingMinorsTask = (fold: WaveFold, pending: readonly NewWaveEvent[]) => Promise<{ key: string; events: NewWaveEvent[] } | null>;

/**
 * What keeps the wave from its review and its merge, as the stage it goes back to; null when nothing does. A look of its
 * own, whatever the sync runs did: it merges what the branch lacks of its sources and makes a conflict work of the wave,
 * also one whose task was cancelled before (`waves.retry`).
 */
async function upstreamHold(fold: WaveFold, upstreams: readonly WaveUpstream[]): Promise<Chooser | null> {
  if (upstreamsHolding("merge", upstreams).length > 0) return choice("building", null);
  const open = openConflict(fold, (await waveTaskViews(fold)).states);
  if (open !== null) return choice("building", null, `task ${open.key} resolves a conflict on ${open.files.join(", ")}`);
  try {
    // The target too, right after an upstream merged into it: a sync run at work would else move the branch while a folder
    // for it is made. A conflict with the target is met and settled by the review and the merge themselves.
    const { central, conflicts } = await mergeSources(fold, upstreams, { withTarget: true });
    const [conflict] = conflicts;
    return conflict === undefined ? null : await sourceConflicted(fold, conflict, conflictLabel(central, conflict));
  } catch (error) {
    return choice("blocked", "infra", `bringing in the waves it comes after: ${oneLine(errorText(error))}; waves.retry`);
  }
}

/** The wave's central branch as its own change is judged: the commits its merged conflict tasks brought in count as sources. */
async function reviewedCentral(fold: WaveFold, upstreams: readonly WaveUpstream[]): Promise<CentralBranch> {
  const central = await centralWithSources(fold, upstreams);
  const resolved: CentralSource[] = [];
  for (const { key, onto } of fold.conflicts) {
    // Not held: its task was cancelled.
    if (await isAncestor(runner.run, fold.repo, onto, `refs/heads/${fold.branch}`)) resolved.push({ id: key, label: key, ref: onto });
  }
  return { ...central, sources: [...central.sources, ...resolved] };
}

/**
 * `reviewing`: held back by `upstreamHold`, else the target brought in, reviewer (the fit pass with the wave's UI check, only when `isFitPassWanted`; without it no review
 * event), then `merge_gates`, the full suite, on the approved commit only: a rejected round costs no suite. Its failure
 * blocks, `gates`, and an orchestrated wave's orchestrator rules on it (`suiteFailed`). A wave whose plan wants its closing
 * minors task builds that first, untested; asked again after the suite, as the plan's other waves may have ended meanwhile. The gate event names the commit it passed on: the merge tests again only
 * another one.
 * - `onTipFixed` runs once the branch holds its sources and the target, so that `tip` is the commit under review
 * - The review folder is released before the reviewer runs: until `suite` holds it again, `root` is somebody else's
 * - Null, so the step runs again from its start: cut short, or the branch moved off the reviewed commit
 */
export async function review(fold: WaveFold, upstreams: readonly WaveUpstream[], closingMinorsTask: ClosingMinorsTask, onTipFixed: () => void): Promise<Chooser | null> {
  const { id } = fold;
  const hold = await upstreamHold(fold, upstreams);
  if (hold !== null) return hold;
  const task = waveTask(fold);
  let root: string;
  try {
    const slot = await holdReviewSlot(fold);
    if (slot === null) return null;
    root = slot.dir;
  } catch (error) {
    return choice("blocked", "infra", `the review folder: ${oneLine(errorText(error))}`);
  }
  try {
    const { config } = await targetConfig(fold, root);
    // The gates and the reviewer see the committed tree only: anything else in the worktree is somebody's work.
    if (await worktreeChanges(runner.run, root, true)) return choice("blocked", "dirty", await dirtyDetail(root));
    const conflicts = await integrateTarget(runner.run, runner.cleanup, root, task, true);
    if (conflicts) return conflicted(fold, "review", conflicts);
    // The target's .gitignore came in: a file it stopped ignoring is no gate output.
    if (await worktreeChanges(runner.run, root, true)) return choice("blocked", "dirty", await dirtyDetail(root));
    const tip = await git(runner.run, root, ["rev-parse", "HEAD"]);
    onTipFixed();
    const central = await reviewedCentral(fold, upstreams);
    const base = await ownChangeBase(central);
    const diff = await treeDiff(runner.run, root, base, await git(runner.run, root, ["rev-parse", "HEAD^{tree}"]));
    // Nothing differs from the target: nothing to review, but its merge is made and recorded, as what builds on it waits
    // for that.
    if (diff.paths.length === 0) return choice("merging", null);
    // A wave given one task its reviewer judged is judged whole: the final review needs a task without a review, two
    // that must fit together, or a user-visible change, which only it checks in the preview.
    const { config: waveConfig } = await loadTaskFiles(runner.cleanup, root, tip);
    // A retry on the approved commit (its suite failed, or its runner stopped) goes straight on to the suite.
    const isTipApproved = fold.reviews.some((review) => isApproved(review) && review.commit === tip);
    const approval: NewWaveEvent[] = [];
    if (!isTipApproved && isFitPassWanted(fold, isUiCheckDue(waveConfig.review_preview, diff.paths))) {
      const round = fold.reviews.length + 1;
      const contracts = await contractsSection(fold);
      const since = await changeSinceApproval(fold, central, tip, contracts.hashWithoutDecisions);
      const isUnchanged = since !== null && since.diff.paths.length === 0;
      if (isUnchanged) {
        log(id, `review round ${round}: the wave's change is the one approved in round ${since.approval.round}`);
        approval.push(approvedAgain(since.approval, round, tip));
      } else {
        log(id, `review round ${round}`);
        await releaseReviewSlot();
        const fit = await reviewFit(fold, { commit: tip, round, diff, contracts, since }, { ...reviewEachDeps, log: (text) => log(id, text) });
        // Cut short: the step runs again (or the stage moved on, or the runner stops).
        if (fit === null) return null;
        const { sessionId, agent, verdict, status, findings, tree, uiChecks, report, usage, wallMs } = fit;
        const scope = since === null ? "whole" : "since_approval";
        const event: FinalReviewEvent = { kind: "review", round, scope, commit: tip, tree, contracts: contracts.hashWithoutDecisions, sessionId, agent, verdict, status, findings, ...settlementRecord(fit), ...(uiChecks === undefined ? {} : { uiChecks }), ...(report === undefined ? {} : { report }), usage, wallMs };
        if (verdict === "failed") {
          const why = fit.edited.length > 0 ? `the reviewer changed its worktree (${fit.edited.join(", ")}), its verdict is void` : `the reviewer gave no verdict (${fit.error === undefined ? status : oneLine(fit.error)})`;
          return choice("blocked", "review_failed", why, [event]);
        }
        const isDisputed = verdict === "rejected" && findingsToRuleOn(fold, event).length > 0;
        if (isDisputed) {
          // Alone, before the orchestrator's turn: a runner that dies in it does not review again.
          await appendWaveEvents(id, (now) => (now.stage === "reviewing" ? [event] : null));
          return null;
        }
        if (verdict === "rejected") return (now) => rejectedFit(now, event, [event]);
        approval.push(event);
      }
    }
    // The closing minors task changes the branch again: the suite waits for it.
    const closing = hasClosingMinorsTask(fold) ? null : await closingMinorsTask(fold, approval);
    if (closing !== null) return choice("building", null, `the plan's open medium findings: task ${closing.key} fixes them`, [...approval, ...closing.events]);
    // Recorded before the suite: a runner that stops in it does not review again.
    if (approval.length > 0 && (await appendWaveEvents(id, (now) => (now.stage === "reviewing" ? approval : null))) === null) return null;
    return await suite(fold, tip, config, closingMinorsTask);
  } catch (error) {
    return choice("blocked", "infra", `review: ${oneLine(errorText(error))}`);
  }
}

/** The count of `findings` that reject, as text: `1 high`, `2 critical and 1 high`. */
function rejecting(findings: readonly Pick<Finding, "severity">[]): string {
  const counts = SEVERITIES.filter(isRejecting).map((severity) => ({ severity, count: findings.filter((finding) => finding.severity === severity).length }));
  return counts
    .filter(({ count }) => count > 0)
    .map(({ severity, count }) => `${count} ${severity}`)
    .join(" and ");
}

/**
 * The full suite (`merge_gates`) in the review folder on the reviewed commit `tip`, then `merging`; a failure blocks the
 * wave (`suiteFailed`). Null when cut short while queued for the folder, or when the branch is no longer at `tip`.
 */
async function suite(fold: WaveFold, tip: string, config: FactoryConfig, closingMinorsTask: ClosingMinorsTask): Promise<Chooser | null> {
  const { id } = fold;
  const slot = await holdReviewSlot(fold);
  if (slot === null) return null;
  const root = slot.dir;
  const currentTip = await git(runner.run, root, ["rev-parse", "HEAD"]);
  if (currentTip !== tip) {
    log(id, `${fold.branch} moved from the reviewed ${tip} to ${currentTip}: reviewing again`);
    return null;
  }
  log(id, "gates");
  const gateRun = await runGates(config.merge_gates, {
    recordAs: { kind: "landing", wave: id, plan: fold.plan, task: null },
    root,
    exec: runner.run,
    cleanup: runner.cleanup,
    gatesQueue: config.gates,
    // The worktree was clean before the gates: what lies untracked after them is their output.
    clean: true,
    stop: () => stopping,
  });
  const gate = gateRun.steps.length === 0 ? [] : [gateEvent("review", gateRun.steps, tip)];
  const { failing } = gateRun;
  if (failing !== null) return suiteFailed(fold, { ...gateRun, failing }, gate);
  // A gate that rewrote a tracked file passed on a tree the target would never get.
  if (await worktreeChanges(runner.run, root, false)) return choice("blocked", "dirty", await dirtyDetail(root), gate);
  // The plan's other waves may have ended during the suite: this one is then its last and fixes its open medium findings.
  const closing = hasClosingMinorsTask(fold) ? null : await closingMinorsTask(fold, []);
  if (closing !== null) return choice("building", null, `the plan's open medium findings: task ${closing.key} fixes them`, [...gate, ...closing.events]);
  return choice("merging", null, null, gate);
}

/**
 * The stage after the rejecting fit pass `review`, chosen from `now`, the wave's fold under its log lock; `events`: those
 * not recorded yet. The critical and high findings it leaves open become one fix task (`reviewerFixEvents`, counted against `REVIEWER_FIX_CAP`) and the wave builds again;
 * with the cap used up the wave blocks, `rejected`. A supervisor's `waves.add` during the pass moves the wave to
 * `building` itself, so no choice is recorded then (`moveStage`).
 */
export function rejectedFit(now: WaveFold, review: Omit<WaveFinalReview, "at">, events: NewWaveEvent[]): StageChoice {
  const found = `the final review found ${rejecting(standingFindings(review))}`;
  const fix = reviewerFixEvents(now, fitFix(review, rulingsOnStanding(now, review)));
  if (fix === null) return { to: "blocked", reason: "rejected", detail: `${found}; the wave's ${REVIEWER_FIX_CAP} fix tasks are used up`, events };
  return { to: "building", reason: null, detail: `${found}: task ${fix.key} fixes it`, events: [...events, ...fix.events] };
}

/**
 * A conflict: the wave builds again with a conflict task, or (after `CONFLICT_TASKS` against the same target commit, or
 * when a conflicting file is protected) blocks, `conflict`. `events` go before the step's own.
 */
function conflicted(fold: WaveFold, phase: "review" | "merge", files: readonly string[], events: NewWaveEvent[] = []): Promise<Chooser> {
  const detail = `bringing ${fold.target} in conflicts on ${files.join(", ")}`;
  return conflictTask(fold, phase, files).then(
    (task) => (task === null ? choice("blocked", "conflict", `${detail}; its ${CONFLICT_TASKS} conflict tasks against this commit of ${fold.target} are used up`, events) : choice("building", null, `${detail}: task ${task.key} resolves it`, [...events, ...task.events])),
    (error: unknown) => error instanceof ProtectedConflictError ? choice("blocked", "conflict", `${detail}; ${error.message}`, events) : choice("blocked", "infra", `${detail}; adding its conflict task failed: ${oneLine(errorText(error))}`, events),
  );
}

/** A source's conflict met on the way to the review or the merge; it comes from a new commit or a retry, so no cap counts it. */
async function sourceConflicted(fold: WaveFold, conflict: SyncConflict, label: string): Promise<Chooser> {
  const detail = `bringing ${label} in conflicts on ${conflict.files.join(", ")}`;
  try {
    const task = await conflictTask(fold, "sync", conflict.files, conflict, label);
    // Null: the branch moved since and no longer conflicts.
    return task === null ? choice("building", null) : choice("building", null, `${detail}: task ${task.key} resolves it`, task.events);
  } catch (error) {
    if (!(error instanceof ProtectedConflictError)) throw error;
    return choice("blocked", "conflict", `${detail}; ${error.message}`);
  }
}

/** `refs/factory/waves/<tag with "/" as "-">-<first 8 of the id>`: where a landed wave keeps its task commits. */
export function waveCommitsRef(declaration: Pick<WaveDeclaration, "id" | "tag">): string {
  return `refs/factory/waves/${declaration.tag.replaceAll("/", "-")}-${declaration.id.slice(0, 8)}`;
}

/** What the coder of a done task changed, by its last hand-over that says so; the task's title when none does (an earlier release). */
async function taskChanges({ sessionPath, title }: TaskView): Promise<string[]> {
  const handOvers = (await sessionEntries(sessionPath, "factory-hand-over")).map(storedHandOver);
  return handOvers.flatMap((handOver) => (handOver?.changes === undefined ? [] : [handOver.changes])).at(-1) ?? [title];
}

/** One `- ` line per change of the wave's done tasks, in the order they merged, each once; its conflict tasks left out. */
async function changeBullets(fold: WaveFold): Promise<string> {
  const conflictKeys = new Set(fold.conflicts.map(({ key }) => key));
  const { views } = await waveTaskViews(fold);
  // Read in the wave's order, not the one `views` was filled in: tasks merged at the same time always give the same text.
  const ownTasks = fold.tasks.flatMap(({ key }) => (conflictKeys.has(key) ? [] : (views.get(key) ?? [])));
  const doneTasks = ownTasks.filter((task) => task.state === "done");
  const inMergeOrder = doneTasks.toSorted((a, b) => Date.parse(a.at ?? "") - Date.parse(b.at ?? ""));
  const changes = (await Promise.all(inMergeOrder.map(taskChanges))).flat();
  return [...new Set(changes)].map((change) => `- ${change}`).join("\n");
}

/** `waveCommitMessage`, null where that refuses. */
async function knownCommitMessage({ id }: Pick<WaveFold, "id">): Promise<CommitMessage | null> {
  const { fold, events } = await readWave(id);
  const commit = fold.goal === undefined ? null : landingCommitOf(events);
  // The orchestrator of a merged wave is gone: a refusal would leave its plan unable to land.
  const isMessageMissing = fold.goal !== undefined && commit === null && fold.stage !== "merged";
  if (isMessageMissing) return null;
  const { title, body } = commit ?? { title: fold.title, body: "" };
  const parts = [body.trim(), await changeBullets(fold)].filter((part) => part !== "");
  return { title, body: parts.join("\n\n").trimEnd() };
}

/**
 * The message of the one commit a wave leaves, from stored records alone: its orchestrator's title and sentences, without a goal
 * its own title, then its coders' changes. Refuses only for a wave with a goal that has not merged and whose orchestrator
 * gave no message; one that merged without (an earlier release) has its own title.
 */
export async function waveCommitMessage(wave: WaveFold): Promise<CommitMessage> {
  const message = await knownCommitMessage(wave);
  if (message === null) throw new FactoryError("refused", `the orchestrator of wave ${wave.tag} gave no commit message; waves.retry asks it again`);
  return message;
}

/** What a landed wave's `merge` event says: the target's range and the ref of its commits. */
type Landed = { from: string; to: string; ref: string; commits: number; subjects: string[] };

/** Holds the commit the wave's last try to land was about to move the target to. */
export const landingCommitPath = (id: string): string => join(waveDir(id), "landing-commit");

/** The landed commit of the wave that an earlier runner left without its `merge` event; null when none reached the target. */
async function findLanding({ id, repo, target }: WaveFold): Promise<string | null> {
  const commit = await ifMissing(readFile(landingCommitPath(id), "utf8"), null);
  // A commit the repository no longer holds, pruned after a refused move, is on no target.
  if (commit === null || !(await isCommitPresent(runner.cleanup, repo, commit))) return null;
  return (await isAncestor(runner.cleanup, repo, commit, `refs/heads/${target}`)) ? commit : null;
}

/** The landing of the wave at `commit`, read from git; sets the ref that keeps its task commits, as its branch goes. */
async function keepLandedCommits(fold: WaveFold, commit: string): Promise<Landed> {
  const { repo } = fold;
  const exec = runner.cleanup;
  const ref = waveCommitsRef(fold);
  // The factory's git shows the branch's last commit as the last parent of either form; a wave without commits has the target's.
  const [to, from, lastCommit = from] = (await git(exec, repo, ["rev-list", "--parents", "-n", "1", commit])).split(" ");
  await git(exec, repo, ["update-ref", "-m", "factory: the wave's commits", ref, lastCommit]);
  const subjects = await ownSubjects(exec, repo, from, lastCommit);
  return { from, to, ref, commits: subjects.length, subjects };
}

/** Records who made the one commit a wave without a plan left; a failure is told, the landing stands. */
async function recordWaveLanding(fold: WaveFold, { from, to }: Pick<Landed, "from" | "to">): Promise<void> {
  const { id, repo, target, plan, specifications = [] } = fold;
  if (plan !== null) return;
  try {
    const commits = await git(runner.cleanup, repo, ["rev-list", "--reverse", "--topo-order", "--no-merges", `${from}..${to}`]);
    // The landed commit is no merge when the wave had no commit of its own.
    const originals = commits.split("\n").filter((commit) => commit !== "" && commit !== to);
    const authors = await waveAuthors(await readWave(id));
    await recordLandedCommits([{ commit: to, repo, target, kind: "wave", plan, waves: [id], goals: specifications, ...authors, originals }]);
  } catch (error) {
    const failure = `who made the landed commit ${to} is not recorded: ${errorText(error)}`;
    log(id, failure);
    await noteToSupervisor(id, `The wave landed on ${target}, but ${failure}`, null);
  }
}

/**
 * Deletes a landed wave's central branch, its review folder released first (git refuses a branch checked out). Logs a
 * failure. It runs to its end also once the runner is told to stop: the target has moved already.
 */
async function dropBranch(fold: WaveFold): Promise<void> {
  await releaseReviewSlot();
  try {
    await cleanUpCentral(waveCentral(fold), { isLanded: true });
  } catch (error) {
    log(fold.id, `the branch ${fold.branch} stays: ${errorText(error)}`);
  }
}

/** A merged wave's points appended to its plan's list (`recordWavePoints`), answering their counts. */
export type RecordPoints = (view: WaveView, events: readonly WaveEvent[]) => Promise<PointsSummary>;

/**
 * `merging`: held back by `upstreamHold`, else the merge queue, merge gates and the move of the target to the wave's landing commit. The merge gates
 * are skipped on the commit they passed on after the review (`gatedCommit`): they run again only when the target moved since.
 */
export async function merge(fold: WaveFold, upstreams: readonly WaveUpstream[], recordPoints: RecordPoints): Promise<Chooser | null> {
  const { id } = fold;
  /** The end of a landing: its record, the branch gone, the `merge` event, the wave's points on its plan's list. */
  const landed = async (merge: Omit<WaveMerge, "at">, gate: NewWaveEvent[]) => {
    await recordWaveLanding(fold, merge);
    await dropBranch(fold);
    // The target moved: that is recorded even when the runner stops, the merge is not run twice.
    return choice("merged", null, null, [...gate, { kind: "merge", ...merge }, ...(await pointsEvents(fold, recordPoints))]);
  };
  // A runner that died after the target moved: the landing is finished, never made twice.
  let earlierLanding: Landed | null;
  try {
    const earlierCommit = await findLanding(fold);
    earlierLanding = earlierCommit === null ? null : await keepLandedCommits(fold, earlierCommit);
  } catch (error) {
    return choice("blocked", "infra", `looking for an earlier landing on ${fold.target}: ${oneLine(errorText(error))}; waves.retry`);
  }
  if (earlierLanding !== null) return landed(earlierLanding, []);
  const hold = await upstreamHold(fold, upstreams);
  if (hold !== null) return hold;
  let message: CommitMessage;
  try {
    message = await waveCommitMessage(fold);
  } catch (error) {
    return choice("blocked", "infra", `its commit message: ${oneLine(errorText(error))}`);
  }
  let root: string;
  let config: FactoryConfig;
  try {
    const slot = await holdReviewSlot(fold);
    if (slot === null) return null;
    root = slot.dir;
    config = (await targetConfig(fold, root)).config;
  } catch (error) {
    return choice("blocked", "infra", `the merge folder: ${oneLine(errorText(error))}`);
  }
  let landingStartedAt: string | null = null;
  let renderError: string | null = null;
  const outcome = await landCentral(waveCentral(fold), {
    recordAs: { kind: "landing", wave: id, plan: fold.plan, task: null },
    exec: runner.run,
    cleanup: runner.cleanup,
    root,
    base: fold.base,
    config,
    beforeMove: async (move) => {
      await writeAtomic(landingCommitPath(id), move.commit);
      // Right before the move, after every gate: a retried move starts the landing again.
      landingStartedAt = new Date().toISOString();
    },
    status: (text) => log(id, `merge: ${text}`),
    renderFailed: (reason) => {
      renderError = reason;
    },
    acceptanceTests: fold.tasks.flatMap((task) => testFiles(task, ["acceptance"])),
    // A wave that reviewed nothing has no gated commit.
    provenCommit: fold.gatedCommit ?? (await unchangedGreenTip(fold)),
    stop: () => stopping,
    message,
    clean: { message, goals: [] },
    // A plan's wave is in the changelog once its plan lands.
    ...(fold.plan === null ? { changelog: [waveLanding(await readWave(id))] } : {}),
  });
  // The event stores the steps alone: `round` and `phase` are the session entry's context.
  const gates = outcome.gates.filter((gate: GateData) => gate.phase === "merge_gates").map(({ round: _round, phase: _phase, ...step }): GateStep => step);
  const gate = gates.length === 0 ? [] : [gateEvent("merge", gates)];
  const { result } = outcome;
  switch (result.kind) {
    case "merged": {
      if (landingStartedAt !== null) await recordRunFact({ fact: "span", wave: id, kind: "landing", agent: null, startedAt: landingStartedAt, endedAt: new Date().toISOString() });
      const { commit, files, config } = result.merge;
      if (renderError !== null) await noteToSupervisor(id, `The wave landed on ${fold.target} at ${commit}, but ${renderError}`, null);
      try {
        return await landed({ ...(await keepLandedCommits(fold, commit)), files, config }, gate);
      } catch (error) {
        return choice("blocked", "infra", `it landed on ${fold.target} at ${commit}, but its commits cannot be kept: ${oneLine(errorText(error))}; waves.retry finishes the landing`, gate);
      }
    }
    case "conflict":
      return conflicted(fold, "merge", result.files, gate);
    case "gate_failed":
      return suiteFailed(fold, result.run, gate);
    case "dirty":
      return choice("blocked", "dirty", await dirtyDetail(root), gate);
    case "conflict_markers":
      return choice("blocked", "conflict", `the wave's change holds conflict markers in ${result.files.join(", ")}: resolve them on ${fold.branch} and waves.retry`, gate);
    case "failed":
      return choice("blocked", "infra", `the merge failed: ${oneLine(result.merge.error ?? "unknown")}`, gate);
  }
}

/** The wave's tip when it changes no file of a target tip known green, so that merge gates would only judge the target. */
async function unchangedGreenTip({ repo, branch, target }: WaveFold): Promise<string | null> {
  const [tip, targetTip] = await Promise.all([tipOf(repo, branch), tipOf(repo, target)]);
  const trees = await git(runner.run, repo, ["rev-parse", `${tip}^{tree}`, `${targetTip}^{tree}`]);
  const [tree, targetTree] = trees.split("\n");
  if (tree !== targetTree) return null;
  const gate = await recordedTargetGate(repo, targetTip, { isWaveMerge });
  return gate?.state === "green" ? tip : null;
}

/**
 * What follows the wave's landing (`followLanding`), once its `merge` event is recorded: that makes the landed commit
 * green without a proof. Nothing without that record: a wave of an earlier release that had nothing to merge has none.
 * The landing stands whatever fails here: the supervisor is told.
 */
export async function followWaveLanding(id: string): Promise<void> {
  const { fold } = await readWave(id);
  if (fold.merge === null) return;
  const { repo, origin } = fold;
  const { from, to: commit } = fold.merge;
  try {
    // The target's rules the landing ran under: they parsed, those the wave brought in may not.
    const { config } = await loadTaskFiles(runner.cleanup, repo, from);
    const push = await followLanding(waveCentral(fold), commit, { config, env: process.env, origin });
    if (push !== null) log(id, push.line);
  } catch (error) {
    log(id, `what follows the landing: ${errorText(error)}`);
    await noteToSupervisor(id, errorText(error), null);
  }
}

/** A wave with a plan: its points appended to the plan's list and their counts; a failure only reported, never stops the landing. */
async function pointsEvents(fold: WaveFold, recordPoints: RecordPoints): Promise<NewWaveEvent[]> {
  if (fold.plan === null) return [];
  try {
    const { view, events } = await lookWave(fold.id);
    return [{ kind: "points", ...(await recordPoints(view, events)) }];
  } catch (error) {
    log(fold.id, `recording the wave's points failed: ${errorText(error)}`);
    await noteToSupervisor(fold.id, `The wave's points did not reach the list of plan ${fold.plan}: ${errorText(error)}`, null);
    return [];
  }
}
