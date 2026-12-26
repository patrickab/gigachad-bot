/**
 * The detached process that drives one wave to rest: `bun wave-runner.ts <wave id>`. No Pi session: the pure steps
 * (`git.ts`, `rebaseWorktree`, `mergeTask`, `review-each.ts`, the merge queue) with the runner's own `Exec`.
 * - Holds the wave's lock for its life (one runner per wave) and loops: clear the poke marker, read the log, act on the
 *   stage (`step`: `build` for orchestrating and building, `review`, `merge`)
 * - Resumable from the log: a stopping runner records no stage change, the next one runs that step again from its start
 * - Never rests while a background job (an orchestrator turn, a task review) runs, and awaits them before it ends
 * - A started wave not yet final reports a move of its repository's target or of its own central branch through
 *   `targetMoved`, whose detached run syncs every branch below; a built wave's own branch is reported by itself too, for the
 *   waves that have it as a source. A failure is only logged, it never stops the wave's own step
 * - Ends without a word only when its own wave was removed; a record the plan stage of a final wave misses is noted to the
 *   supervisor once and the wave rests (`landPlanOrNote`), as looking again brings none back
 * - A wave blocked by gates is retried once its target's tip passed a gate proof (`retryOnGreenTarget`); a passing
 *   proof's end pokes it
 * - The process's composition root: it hands its stages what lies above them: the plan's document
 *   (`planDocument`), the landing of a plan's store (`landPlanStore`) and the plan's steps (points, closing minors task)
 */
import { existsSync } from "node:fs";
import { afterLook, pokeQueuedAfter, startQueuedWave } from "./wave-queue.ts";
import { cancelWaveWork } from "./wave-cancel.ts";
import { recordTimeoutsIn } from "../base/run.ts";
import { errorText, FactoryError, isBusy } from "../base/util.ts";
import { awaitsWaveRuling, waveRests, waveFinal, type WaveFile, type WaveFold } from "./wave-record.ts";
import { clearPoke, lockWave, noteToSupervisor, planNameOf, waveLockPath, wavePokePath, appendWaveEvents, readWave } from "./wave-store.ts";
import { lockHolderPid, unlockFile } from "../base/lock.ts";
import type { WaveStage } from "../answers.ts";
import { targetMoved } from "../central/central.ts";
import { MARKER_POLL_MS, type Next, runner, stopping, stopRunner, log, choice, moveStage, releaseReviewSlot, isJobRunning, settleJobs } from "./wave-process.ts";
import { build, findingLine, recordChangelog, rule } from "./wave-build.ts";
import { followWaveLanding, suiteRulingDetail, review, merge } from "./wave-review.ts";
import { landFinishedPlan } from "../plan/plan-stage.ts";
import { closingMinorsTask, recordWavePoints } from "../plan/plan-points.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { WAVE_RETRY_STEPS } from "../plan/plan-store.ts";
import { retryOnGreenTarget } from "./wave-retry.ts";
import { syncedTips, type SyncedTips } from "./wave-sync.ts";
import { writePlanReport } from "../stats/plan-report.ts";
import { planDocument } from "../views/plan-answer.ts";
import { landPlanStore } from "../views/plan-card.ts";

/**
 * How long a building wave waits for a poke before it looks at its tasks again. `FACTORY_WAVE_POLL_MS` (tests only)
 * sets it: a test proves a poke wakes the runner, not this poll.
 */
const POLL_MS = Number(process.env.FACTORY_WAVE_POLL_MS) || 10_000;

/** How long a runner waits for the lock: a poke that started it hands it over right after the spawn. */
const HAND_WAIT_MS = 10_000;

/** How often a running review looks at the log for a stage change. */
const STAGE_POLL_MS = 250;

const isNotFound = (error: unknown): boolean => error instanceof FactoryError && error.code === "not_found";

/**
 * Runs `act` while watching the wave's log: once the wave left `stage` (a `waves.add` moved it back to `building`,
 * the wave was removed) the running commands are killed, so the step ends at once; its stage change then loses its
 * compare-and-append. The commands run again afterwards unless the runner stops.
 */
async function whileAt<T>(id: string, stage: WaveStage, act: () => Promise<T>): Promise<T> {
  let done = false;
  const watch = (async () => {
    while (!done) {
      await Bun.sleep(STAGE_POLL_MS);
      if (done) return;
      const now = await readWave(id).then(
        (file) => file.fold.stage,
        (error: unknown) => (isNotFound(error) ? "removed" : stage),
      );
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
    await watch;
    if (!stopping) runner.reset();
  }
}

/** What this runner told others of its wave. */
interface Reported {
  /** What it reported moved last; null before its first report. */
  tips: SyncedTips | null;
  /** It poked the waves after this one because this one is built. */
  isBuilt: boolean;
}

// DECISION GATE: Which stage runs next (start, ruling, orchestrate, build, review, merge): factory, from the wave's stage and events
/**
 * One look at the wave and the step its stage asks for. `queued`: starts when every wave it waits for is built
 * (`startQueuedWave`), else rests until one of them pokes it. Built (once per runner) or final: pokes the waves that
 * come after it; a final one also lands its plan,
 * and waits instead of resting while that landing waits on uncommitted files of the target's checkout (nothing pokes it).
 */
async function step(id: string, reported: Reported): Promise<Next> {
  const wave = await readWave(id);
  const { fold, events } = wave;
  if (fold.stage === "queued") return (await startQueuedWave(id)) ? "again" : "rest";
  const isNewlyBuilt = fold.isBuilt && !reported.isBuilt;
  if (isNewlyBuilt || waveFinal(fold.stage)) {
    const failures = await pokeQueuedAfter(id, process.env);
    for (const failure of failures) log(id, `poking a queued wave failed: ${failure}`);
    reported.isBuilt = failures.length === 0;
  }
  const isLandingWaiting = waveFinal(fold.stage) && (await landPlanOrNote(wave));
  if (fold.started && !waveFinal(fold.stage)) {
    const { never } = await afterLook(fold);
    if (never !== null) {
      await cancelStranded(fold, never);
      return "again";
    }
    await reportMovedTarget(fold, reported);
  }
  if (awaitsWaveRuling(fold.stage, fold.goal !== undefined, events)) {
    const findings = (fold.reviews.at(-1)?.findings ?? []).map(findingLine);
    const detail = fold.reason === "rejected" ? [fold.detail ?? "", ...findings].join("\n") : await suiteRulingDetail(fold);
    await rule(fold, null, detail);
    return "again";
  }
  if (waveRests(fold.stage)) {
    if (await retriedOnGreenTarget(fold)) return "again";
    return isLandingWaiting ? "wait" : "rest";
  }
  if (fold.stage === "orchestrating" || fold.stage === "building") return build(fold, planDocument);
  if (fold.stage === "merging") await recordChangelog(fold, events);
  const choose = fold.stage === "reviewing" ? await whileAt(id, "reviewing", () => review(fold, closingMinorsTask)) : await merge(fold, recordWavePoints);
  const chosen = await moveStage(fold, fold.stage, choose);
  if (chosen?.to === "merged") {
    await rewritePlanReport(id);
    await followWaveLanding(id);
  }
  // The review folder is released unless the wave goes on to merge, also when the runner is stopping.
  if (chosen?.to !== "merging") await releaseReviewSlot();
  return "again";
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

/** Cancels a wave stacked on a cancelled wave: its work first, so a runner dying in between repeats the step. */
async function cancelStranded(fold: WaveFold, never: string): Promise<void> {
  const failures = await cancelWaveWork(fold.id, process.env);
  for (const failure of failures) log(fold.id, `cancelling the wave's work failed: ${failure}`);
  const detail = failures.length === 0 ? never : `${never}; the clean-up failed: ${failures.join("; ")}`;
  await moveStage(fold, fold.stage, choice("cancelled", null, detail));
}

/** Waits until a poke marker appears, `POLL_MS` passes or the runner stops. */
async function waitForPoke(id: string): Promise<void> {
  const deadline = Date.now() + POLL_MS;
  while (!stopping && Date.now() < deadline && !existsSync(wavePokePath(id))) await Bun.sleep(MARKER_POLL_MS);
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
    // A background job still runs: its end pokes the wave, so the runner waits for it instead of resting.
    if (next === "rest" && !isJobRunning()) return;
    if (next !== "again") await waitForPoke(id);
  }
}

export async function runWave(id: string): Promise<number> {
  if (!(await takeLock(id))) {
    log(id, "another runner holds the wave");
    return 0;
  }
  // Not awaited: the step goes on, and its own event says what became of it.
  recordTimeoutsIn((timeout) => void appendWaveEvents(id, [{ kind: "timeout", ...timeout }]).catch((error: unknown) => log(id, `recording a timeout: ${errorText(error)}`)));
  const stop = (signal: NodeJS.Signals) => {
    log(id, `${signal}, stopping`);
    stopRunner();
  };
  process.on("SIGTERM", stop);
  process.on("SIGINT", stop);
  const reported: Reported = { tips: null, isBuilt: false };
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
    await unlockFile(waveLockPath(id)).catch(() => undefined);
    recordTimeoutsIn(() => undefined);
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
