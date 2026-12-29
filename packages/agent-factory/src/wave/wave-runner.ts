/**
 * The detached process that drives one wave to rest: `bun wave-runner.ts <wave id>`. No Pi session: the pure steps
 * (`git.ts`, `mergeSources`, `mergeTask`, `review-each.ts`, the merge queue) with the runner's own `Exec`.
 * - Holds the wave's lock for its life (one runner per wave) and loops: clear the poke marker, read the log, act on the
 *   stage (`step`: `build` for orchestrating and building, `review`, `merge`)
 * - Resumable from the log: a stopping runner records no stage change, the next one runs that step again from its start
 * - A review that has its tip starts the wave's map update beside it (`wave-map-update.ts`); one asked for while another
 *   runs follows it; a failure is only logged
 * - Each look, whatever the stage, first completes the cancels asked for its tasks whose caller died (`completeRequestedCancels`)
 * - Never rests while a background job (an orchestrator turn, a task review, the start of the map update) runs, and awaits them before it ends
 * - A final review's rejection with a disputed finding is recorded before its stage change: the next look, also of a new
 *   runner, has the orchestrator rule on it, and the one after acts on what is left (`pendingRejection`)
 * - A ruling that only the unreachable message pools hold back is noted to the supervisor once per block, whose notice
 *   waits for that ruling; the stage's detail cannot say it, as a new stage event would start the block anew
 * - A started wave not yet final reports a move of its repository's target or of its own central branch through
 *   `targetMoved`, whose detached run syncs every branch below; a built wave's own branch is reported by itself too, for the
 *   waves that have it as a source. A failure is only logged, it never stops the wave's own step
 * - Its first look at an ended orchestrated wave, also after a cancel, tells the message pools that its orchestrator takes
 *   no more turns, so that undelivered messages go back at once; a hint, whose failure is only logged
 * - Ends without a word only when its own wave was removed; a record the plan stage of a final wave misses is noted to the
 *   supervisor once and the wave rests (`landPlanOrNote`), as looking again brings none back
 * - A final wave without a kept record records it on a later look (`recordWaveKept`): the runner waits while a transcript
 *   is out of reach; any other failure is logged once and the runner rests
 * - A wave blocked by gates is retried once its target's tip passed a gate proof (`retryOnGreenTarget`); a passing
 *   proof's end pokes it
 * - The process's composition root: it hands its stages what lies above them: the index of the waves around the wave
 *   (`surroundingsText`), the landing of a plan's store (`landPlanStore`) and the plan's steps (points, closing minors task)
 */
import { existsSync } from "node:fs";
import { standingChanged } from "../agents/message-client.ts";
import { postAddress } from "../agents/messages.ts";
import { waveUpstreams, type WaveUpstream } from "./wave-links.ts";
import { recordWaveKept } from "./wave-kept.ts";
import { completeRequestedCancels } from "./wave-task-steps.ts";
import { noteLostUpstreams, pokeLinkedWaves, startQueuedWave } from "./wave-queue.ts";
import { reportIgnoredKeysTo } from "../base/config.ts";
import { recordTimeoutsIn } from "../base/run.ts";
import { errorText, FactoryError, fileStamp, isBusy, unlessRemoved } from "../base/util.ts";
import { findingsToRuleOn, pendingRejection, standingFindings } from "./finding-rulings.ts";
import { awaitsWaveRuling, waveRests, waveFinal, type WaveFile, type WaveFinalReview, type WaveFold } from "./wave-record.ts";
import { PoolsUnreachableError } from "./orchestrator.ts";
import { clearPoke, lockWave, noteToSupervisor, planNameOf, waveLockPath, wavePokePath, appendWaveEvents, readWave, waveChangedPath } from "./wave-store.ts";
import { lockHolderPid, unlockFile } from "../base/lock.ts";
import type { WaveStage } from "../answers.ts";
import { findingText } from "../task/findings.ts";
import { targetMoved } from "../central-worktree/central.ts";
import { MARKER_POLL_MS, type Next, runner, stopped, stopping, stopRunner, log, moveStage, releaseReviewSlot, isJobRunning, runInBackground, settleJobs } from "./wave-process.ts";
import { build, recordChangelog, rule, ruleOnReview } from "./wave-build.ts";
import { followWaveLanding, rejectedFit, suiteRulingDetail, review, merge } from "./wave-review.ts";
import { landFinishedPlan } from "../plan/plan-stage.ts";
import { closingMinorsTask, recordWavePoints } from "../plan/plan-points.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { WAVE_RETRY_STEPS } from "../plan/plan-store.ts";
import { updateWaveMap } from "./wave-map-update.ts";
import { noteIgnoredKeys } from "./wave-update.ts";
import { retryOnGreenTarget } from "./wave-retry.ts";
import { syncedTips, type SyncedTips } from "./wave-sync.ts";
import { writePlanReport } from "../stats/plan-report.ts";
import { surroundingsText } from "../views/plan-answer.ts";
import { landPlanStore } from "../views/plan-card.ts";

/**
 * How long a building wave waits for a poke before it looks at its tasks again. `FACTORY_WAVE_POLL_MS` (tests only)
 * sets it: a test proves a poke wakes the runner, not this poll.
 */
const POLL_MS = Number(process.env.FACTORY_WAVE_POLL_MS) || 10_000;

/** How long a runner waits for the lock: a poke that started it hands it over right after the spawn. */
const HAND_WAIT_MS = 10_000;

/** How often a running step looks at the wave's change marker for a stage change. */
const STAGE_POLL_MS = 250;

/** How long an unchanged marker is trusted: an append whose marker was not written is seen after this at the latest. */
const STAGE_REREAD_MS = 45_000;

const isNotFound = (error: unknown): boolean => error instanceof FactoryError && error.code === "not_found";

/**
 * Runs `act` while watching the wave's change marker, and its log where the marker moved: once the wave left `stage` (a `waves.add` moved it back to `building`,
 * the wave was removed) the running commands are killed, so the step ends at once; its stage change then loses its
 * compare-and-append. The commands run again afterwards unless the runner stops.
 */
async function whileAt<T>(id: string, stage: WaveStage, act: () => Promise<T>): Promise<T> {
  let done = false;
  const ended = Promise.withResolvers<void>();
  const watch = (async () => {
    let lastRead: { stamp: string | null; at: number } | null = null;
    let lastFailure: string | null = null;
    while (!done) {
      // The end of `act` ends the wait: a step never lasts until the next look.
      await Promise.race([ended.promise, Bun.sleep(STAGE_POLL_MS)]);
      if (done) return;
      // Taken before the read, so that an append during the read makes the next look read again.
      const stamp = fileStamp(waveChangedPath(id));
      const isReadCurrent = lastRead !== null && lastRead.stamp === stamp && Date.now() - lastRead.at < STAGE_REREAD_MS;
      if (isReadCurrent) continue;
      let now: WaveStage | "removed";
      try {
        now = (await unlessRemoved(readWave(id)))?.fold.stage ?? "removed";
      } catch (error) {
        // A failed read tells nothing: the next look reads again, a lasting failure is logged once.
        const failure = errorText(error);
        if (failure !== lastFailure) log(id, `looking whether the wave left ${stage}: ${failure}`);
        lastFailure = failure;
        continue;
      }
      lastFailure = null;
      lastRead = { stamp, at: Date.now() };
      if (now !== stage) {
        log(id, `the wave left ${stage} (${now}): stopping the running step`);
        runner.cancel();
        return;
      }
    }
  })();
  try {
    return await act();
  } finally {
    done = true;
    ended.resolve();
    await watch;
    if (!stopping) runner.reset();
  }
}

/** What this runner told others of its wave, and what it gave up on. */
interface Reported {
  /** What it reported moved last; null before its first report. */
  tips: SyncedTips | null;
  /** It poked the waves linked to this one because this one is built. */
  isBuilt: boolean;
  /** It told the message pools that the wave ended. */
  isEnd: boolean;
  /** Recording the wave's kept figures failed; this runner does not try again. */
  hasKeptFailed: boolean;
}

// DECISION GATE: Which stage runs next (start, ruling, orchestrate, build, review, merge): factory, from the wave's stage and events
/**
 * One look at the wave and the step its stage asks for, its upstreams read once for all of it. `queued`: starts when none
 * of them holds its start (`startQueuedWave`), else rests until one of them pokes it. Built (once per runner) or final:
 * pokes the waves that have it as an upstream; a final one also lands its plan,
 * and waits instead of resting while that landing waits on uncommitted files of the target's checkout (nothing pokes it).
 */
async function step(id: string, reported: Reported): Promise<Next> {
  const wave = await readWave(id);
  const { fold, events } = wave;
  await completeRequestedCancels(fold.tasks.map((task) => task.id), (text) => log(id, text));
  const upstreams = waveFinal(fold.stage) ? [] : await waveUpstreams(fold);
  await noteLostUpstreams(wave, upstreams);
  if (fold.stage === "queued") return (await startQueuedWave(fold, upstreams, WAVE_RETRY_STEPS.isPlanLanding, stopped.signal)) ? "again" : "rest";
  const isNewlyBuilt = fold.isBuilt && !reported.isBuilt;
  if (isNewlyBuilt || waveFinal(fold.stage)) {
    const failures = await pokeLinkedWaves(fold, process.env);
    for (const failure of failures) log(id, `poking a wave linked to it failed: ${failure}`);
    reported.isBuilt = failures.length === 0;
  }
  if (waveFinal(fold.stage) && fold.goal !== undefined && !reported.isEnd) {
    reported.isEnd = true;
    await standingChanged(postAddress({ role: "orchestrator", wave: id })).catch((error: unknown) => log(id, `telling the message pools of the wave's end: ${errorText(error)}`));
  }
  const isLandingWaiting = waveFinal(fold.stage) && (await landPlanOrNote(wave));
  if (fold.started && !waveFinal(fold.stage)) await reportMovedTarget(fold, reported);
  if (awaitsWaveRuling(fold.stage, fold.goal !== undefined, events)) {
    const lastReview = fold.reviews.at(-1);
    const findings = lastReview === undefined ? [] : standingFindings(lastReview).map(findingText);
    const detail = fold.reason === "rejected" ? [fold.detail ?? "", ...findings].join("\n") : await suiteRulingDetail(fold);
    return ruleOncePoolsAnswer(wave, () => rule(fold, null, detail));
  }
  const rejection = pendingRejection(wave);
  if (rejection !== null) return settleRejection(wave, rejection);
  if (waveRests(fold.stage)) {
    if (await retriedOnGreenTarget(fold)) return "again";
    const isKeptPending = waveFinal(fold.stage) && fold.kept === undefined && (await isKeptRecordWaiting(id, reported));
    return isLandingWaiting || isKeptPending ? "wait" : "rest";
  }
  if (fold.stage === "orchestrating" || fold.stage === "building") return build(fold, upstreams, surroundingsText);
  if (fold.stage === "merging") await recordChangelog(fold, events);
  const choose =
    fold.stage === "reviewing"
      ? await whileAt(id, "reviewing", () => review(fold, upstreams, closingMinorsTask, () => startMapUpdate(fold, upstreams)))
      : await merge(fold, upstreams, recordWavePoints);
  const chosen = await moveStage(fold, fold.stage, choose);
  if (chosen?.to === "merged") {
    await rewritePlanReport(id);
    await followWaveLanding(id);
  }
  // The review folder is released unless the wave goes on to merge, also when the runner is stopping.
  if (chosen?.to !== "merging") await releaseReviewSlot();
  return "again";
}

/** Records the final wave's kept figures; true while a transcript is out of reach, so that a later look has to. */
async function isKeptRecordWaiting(id: string, reported: Reported): Promise<boolean> {
  if (reported.hasKeptFailed) return false;
  try {
    return !(await recordWaveKept(id));
  } catch (error) {
    reported.hasKeptFailed = true;
    log(id, `recording its kept figures: ${errorText(error)}`);
    return false;
  }
}

/** Per wave of this process: the map update asked for last and not yet begun. */
const dueMapUpdates = new Map<string, () => Promise<void>>();

/** Has scouts update the stale pages of the wave's own change; nothing waits for them and the wave does not change by it. */
export function startMapUpdate(fold: WaveFold, upstreams: readonly WaveUpstream[]): void {
  const { id } = fold;
  dueMapUpdates.set(id, () => updateWaveMap(fold, upstreams, (text) => log(id, text), process.env));
  runInBackground(id, "map-update", async () => {
    for (let update = dueMapUpdates.get(id); update !== undefined && !stopping; update = dueMapUpdates.get(id)) {
      dueMapUpdates.delete(id);
      // Caught per update: one that fails must not take the one due after it down with it.
      await update().catch((error: unknown) => log(id, `map-update: ${errorText(error)}`));
    }
    return false;
  });
}

const RULING_WAITS_NOTE = "the orchestrator's ruling on this wave waits for the message pools, which cannot be reached";

/** Has the orchestrator rule on the disputed findings of the wave's `rejection`, else acts on what its ruling left open. */
async function settleRejection(wave: WaveFile, rejection: WaveFinalReview): Promise<Next> {
  const { fold } = wave;
  const isRulingDue = findingsToRuleOn(fold, rejection).length > 0;
  if (isRulingDue) return ruleOncePoolsAnswer(wave, () => whileAt(fold.id, "reviewing", () => ruleOnReview(fold, rejection)));
  await moveStage(fold, "reviewing", (now) => rejectedFit(now, rejection, []));
  return "again";
}

/** Runs `ruling`, a turn of the wave's orchestrator, or waits while only the message pools cannot be reached. */
async function ruleOncePoolsAnswer({ fold, events }: WaveFile, ruling: () => Promise<void>): Promise<Next> {
  try {
    await ruling();
    return "again";
  } catch (error) {
    if (!(error instanceof PoolsUnreachableError)) throw error;
    log(fold.id, error.message);
    const sinceStage = events.slice(events.findLastIndex((event) => event.kind === "stage"));
    const isNoted = sinceStage.some((event) => event.kind === "note" && event.text === RULING_WAITS_NOTE);
    if (!isNoted) await noteToSupervisor(fold.id, RULING_WAITS_NOTE, null);
    return "wait";
  }
}

/** `landFinishedPlan`; a record it misses, e.g. the plan's in the brainstorm, is noted to the supervisor once and leaves nothing to wait for. */
async function landPlanOrNote({ fold, events }: WaveFile): Promise<boolean> {
  try {
    return await landFinishedPlan(fold, landPlanStore);
  } catch (error) {
    if (fold.plan === null || !isNotFound(error)) throw error;
    const text = `plan ${planNameOf(fold.plan)} cannot land: ${errorText(error)}`;
    log(fold.id, text);
    const isNoted = events.some((event) => event.kind === "note" && event.text === text);
    if (!isNoted) await noteToSupervisor(fold.id, text, null, "plan_failed");
    return false;
  }
}

/** The repository target the wave's central branch descends from: its plan's target, else its own. */
async function repositoryTarget(fold: WaveFold): Promise<string> {
  const plan = fold.plan === null ? null : await readPlanState(fold.plan);
  return plan?.target ?? fold.target;
}

/**
 * Reports the wave's repository target as moved when it or the wave's own branch did since this runner's last report: a
 * commit made outside the factory and a task's merge into the wave are told by nobody else. That run reaches the wave itself;
 * a built wave's moved branch is reported too, for the waves with another target that build on it. A failure is only logged.
 */
async function reportMovedTarget(fold: WaveFold, reported: Reported): Promise<void> {
  try {
    const target = await repositoryTarget(fold);
    const tips = await syncedTips(fold, target);
    const last = reported.tips;
    const isBranchMoved = tips.branch !== last?.branch;
    if (tips.target === last?.target && !isBranchMoved) return;
    reported.tips = tips;
    await targetMoved(fold.repo, target, process.env, fold.origin);
    if (fold.isBuilt && isBranchMoved) await targetMoved(fold.repo, fold.branch, process.env, fold.origin);
  } catch (error) {
    log(fold.id, `reporting the moved target: ${errorText(error)}`);
  }
}

/** Whether the wave, blocked by gates, was retried on a green tip of its repository target or its own; a failure is only logged. */
async function retriedOnGreenTarget(fold: WaveFold): Promise<boolean> {
  try {
    const branches = [...new Set([await repositoryTarget(fold), fold.target])];
    return await retryOnGreenTarget(fold, branches, process.env, WAVE_RETRY_STEPS);
  } catch (error) {
    log(fold.id, `retrying on a green target: ${errorText(error)}`);
    return false;
  }
}

/** Rewrites the report of the wave's plan, if it has one; a failure is only logged: it must not fail the runner's step. */
async function rewritePlanReport(id: string): Promise<void> {
  try {
    const { fold } = await readWave(id);
    if (fold.plan !== null) await writePlanReport(fold.plan);
  } catch (error) {
    log(id, `rewriting the plan's report: ${errorText(error)}`);
  }
}

/**
 * Waits until a poke marker appears, `POLL_MS` passes or the runner stops. The runner of a resting wave waits only for
 * its background jobs, whose end pokes nothing when they changed nothing: the last one ends the wait.
 */
async function waitForPoke(id: string, isResting: boolean): Promise<void> {
  const deadline = Date.now() + POLL_MS;
  while (!stopping && Date.now() < deadline && !existsSync(wavePokePath(id)) && !(isResting && !isJobRunning())) await Bun.sleep(MARKER_POLL_MS);
}

/** Whether this process holds the wave's lock now: taken, or handed by the poke that started it (waited for). */
async function takeLock(id: string): Promise<boolean> {
  const deadline = Date.now() + HAND_WAIT_MS;
  for (;;) {
    if ((await lockHolderPid(waveLockPath(id))) === process.pid) return true;
    try {
      await lockWave(id);
      return true;
    } catch (error) {
      if (!isBusy(error)) throw error;
    }
    if (Date.now() >= deadline) return false;
    await Bun.sleep(20);
  }
}

/** Whether the wave's own record was removed. */
const isWaveGone = (id: string): Promise<boolean> => readWave(id).then(() => false, isNotFound);

/** Runs the wave until it rests (or the runner stops); the caller holds the lock. */
async function drive(id: string, reported: Reported): Promise<void> {
  while (!stopping) {
    await clearPoke(id);
    let next: Next;
    try {
      next = await step(id, reported);
    } catch (error) {
      log(id, `step: ${errorText(error)}`);
      // A removed wave has nothing left to drive.
      if (await isWaveGone(id)) return;
      next = "wait";
    }
    // A background job still runs: the runner looks again after it instead of resting.
    if (next === "rest" && !isJobRunning()) return;
    if (next !== "again") await waitForPoke(id, next === "rest");
  }
}

export async function runWave(id: string): Promise<number> {
  if (!(await takeLock(id))) {
    log(id, "another runner holds the wave");
    return 0;
  }
  // Not awaited: the step goes on, and its own event says what became of it.
  recordTimeoutsIn((timeout) => void appendWaveEvents(id, [{ kind: "timeout", ...timeout }]).catch((error: unknown) => log(id, `recording a timeout: ${errorText(error)}`)));
  reportIgnoredKeysTo((text) => noteIgnoredKeys(id, text));
  const stop = (signal: NodeJS.Signals) => {
    log(id, `${signal}, stopping`);
    stopRunner();
  };
  process.on("SIGTERM", stop);
  process.on("SIGINT", stop);
  const reported: Reported = { tips: null, isBuilt: false, isEnd: false, hasKeptFailed: false };
  try {
    for (;;) {
      await drive(id, reported);
      await unlockFile(waveLockPath(id));
      // A poke that found the lock still taken left its marker for this runner: look again if nobody else took over.
      if (stopping || !existsSync(wavePokePath(id))) return 0;
      try {
        await lockWave(id);
      } catch (error) {
        if (isBusy(error)) return 0;
        throw error;
      }
    }
  } finally {
    await settleJobs();
    await releaseReviewSlot().catch((error: unknown) => log(id, `releasing the review folder: ${errorText(error)}`));
    await unlockFile(waveLockPath(id)).catch((error: unknown) => log(id, `removing the lock ${waveLockPath(id)}: ${errorText(error)}`));
    recordTimeoutsIn(() => undefined);
    reportIgnoredKeysTo(null);
    process.off("SIGTERM", stop);
    process.off("SIGINT", stop);
  }
}

if (import.meta.main) {
  const [id] = process.argv.slice(2);
  if (!id) {
    console.error("usage: bun wave-runner.ts <wave id>");
    process.exit(2);
  }
  runWave(id)
    .catch((error: unknown) => {
      log(id, errorText(error));
      return 1;
    })
    .then((code) => process.exit(code));
}
