/**
 * `waves.retry`: a blocked or interrupted wave run again (`retryWave`), with its interrupted tasks and those blocked on
 * a lost engine (`isEngineBlock`).
 * - A task whose cancel is asked for and not yet recorded is not run again: the next look of the wave's runner completes it
 * - Those tasks' runners start before the wave leaves `blocked`: a look of its runner would block it again
 * - The plan's steps (`RetryPlanSteps`) come from the caller: plan/ lies above wave (`WAVE_RETRY_STEPS` in `plan-store.ts`).
 *   A plan's wave syncs its central branch first; a conflict blocks the wave and ends the retry
 * - A wave blocked for a cancelled conflict task goes on to its review, which meets the conflict again
 * - A cancelled conflict task of an earlier release left the central branch on the target's tip: the retry puts it back before the wave goes on,
 *   else a review would find the wave's change gone; a branch it cannot put back keeps the wave blocked
 * - A stage change is a compare-and-append on the log (`wave-store.ts`), then a poke
 * - Automatic retry (`retryOnGreenTarget`, from the wave's runner): a wave blocked by gates is retried once per target
 *   tip whose first passing gate proof ended after the block; a wave whose own work fails blocks again after that proof,
 *   so it waits for the next tip. No diagnosis of whose failure it was
 * - Only a requested retry proves a tip again that a gate failed on; the automatic one takes the red proof as it is
 */
import type { WaveDeclaration, WaveStage, WaveView } from "../answers.ts";
import type { RunnerEnv } from "../task/launch.ts";
import { isCancelRequested, readTask } from "../task/tasks.ts";
import { isEngineBlock } from "../task/state.ts";
import { errorText, FactoryError, oneLine, short } from "../base/util.ts";
import { isBlockedByGates, waveFinal, type NewWaveEvent, type WaveFold } from "./wave-record.ts";
import { upstreamsHolding } from "../wave-graph/upstreams.ts";
import { waveUpstreams } from "./wave-links.ts";
import { appendWaveEvents, findWave, noteToSupervisor, pokeWaveRunner } from "./wave-store.ts";
import { redBaseBlock, reproveWave } from "./wave-proof-gate.ts";
import { proofsOfCommit, type LandedCommits, type ProofView } from "../central-worktree/central.ts";
import { git } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { restoreConflictBranch } from "./wave-fixes.ts";
import { retryRestingTask } from "./wave-task-steps.ts";
import { lookWave, waveTaskViews } from "./wave-views.ts";

/** The tip of the wave's target a retry works from; `conflict` when syncing a plan's central branch conflicts. */
export type RetryBase = (declaration: WaveDeclaration) => Promise<{ commit: string; conflict: string | null }>;

/** The plan steps of a retry. */
export type RetryPlanSteps = {
  retryBase: RetryBase;
  /** Whether a plan's landing produced the commit: it needs no new proof. */
  isPlanLanding: LandedCommits["isPlanLanding"];
};

type RetryResult = { wave: WaveView; commit: string; retried: string[]; refused: { id: string; why: string }[] };

/** The wave's stage, `interrupted (<stage> ...)` when no runner drives it. */
function waveStageText(view: WaveView): string {
  return view.interrupted ? `interrupted (${view.stage}, no runner)` : view.stage;
}

/** Appends `events` when the wave is at `from` (compare-and-append), else `refused` naming `what`. */
async function moveWave(id: string, from: WaveStage, what: string, events: NewWaveEvent[]): Promise<void> {
  await appendWaveEvents(id, (fold) => {
    if (fold.stage !== from) throw new FactoryError("refused", `wave ${short(id)} is ${fold.stage}, ${what}`);
    return events;
  });
}

/** Retries the wave `waveId` names; `provesRedAgain`: a tip of its target known red is proven again, as someone asked for the retry. */
export async function retryWave(waveId: string, env: RunnerEnv | undefined, { retryBase, isPlanLanding }: RetryPlanSteps, provesRedAgain = true): Promise<RetryResult> {
  const file = await findWave(waveId);
  const { view } = await lookWave(file.declaration.id);
  const { id } = view;
  if (!view.actions.includes("waves.retry")) throw new FactoryError("refused", `wave ${short(id)} is ${waveStageText(view)}, retry needs blocked (not rejected: rule on it with waves.add or a ruling) or interrupted`);
  const { commit, conflict } = await retryBase(file.declaration);
  const blockOnConflict = async (detail: string): Promise<RetryResult> => {
    await appendWaveEvents(id, (fold) => (waveFinal(fold.stage) ? null : [{ kind: "stage", stage: "blocked", reason: "conflict", detail }]));
    return { wave: (await lookWave(id)).view, commit, retried: [], refused: [] };
  };
  if (conflict !== null) return blockOnConflict(`${conflict}; waves.retry tries again after that merge`);
  const { states, views } = await waveTaskViews(file.fold);
  // Blocked with tasks not started or not finished (a launch failed): build again, the runner starts them. Blocked
  // otherwise: review and merge again, the target brought in anew. Interrupted: the runner resumes the stage the log holds.
  if (view.stage === "blocked") {
    const restored = await restoreConflictBranch(file.fold, states);
    if (restored !== null && !restored.isBack) return blockOnConflict(restored.detail);
  }
  // Its tasks a dead runner left running (`interrupted`) or that lost the engine run again through `tasks.retry`'s
  // internals; a refusal is named in the answer and keeps no other from its retry.
  const outcomes = await Promise.all(
    [...views.values()]
      .filter((task) => (task.interrupted || isEngineBlock(task)) && !isCancelRequested(task.id))
      .map(async (task) => {
        try {
          await retryRestingTask(await readTask(task.id), env, view.stage === "blocked");
          return { id: task.id, why: null };
        } catch (error) {
          return { id: task.id, why: oneLine(errorText(error)) };
        }
      }),
  );
  const retried = outcomes.filter((outcome) => outcome.why === null).map((outcome) => outcome.id);
  const refused = outcomes.flatMap((outcome) => (outcome.why === null ? [] : [{ id: outcome.id, why: outcome.why }]));
  if (view.stage === "blocked") {
    // Blocked at its start: queued again, it starts once its branch can.
    const unfinished = view.tasks.some((task) => task.state !== "done" && task.state !== "cancelled");
    const isHeldBack = upstreamsHolding("merge", await waveUpstreams(file.fold)).length > 0;
    let to: WaveStage = unfinished || isHeldBack ? "building" : "reviewing";
    // An orchestrator that ended without orchestration or without a task: its turn runs again.
    if (file.fold.goal !== undefined && file.fold.orchestration === null) to = "orchestrating";
    if (!file.fold.started) to = "queued";
    // Blocked by a failed gate proof: the target's tip is proven again.
    const reproved = await reproveWave(file.fold, env ?? process.env, isPlanLanding, provesRedAgain);
    // A tip known red blocks the wave here: from `orchestrating` it would block only after its orchestrator planned.
    const redBlock = await redBaseBlock({ proof: reproved?.proof, target: file.fold.target });
    const moved: NewWaveEvent[] = redBlock.length > 0 ? redBlock : [{ kind: "stage", stage: to, reason: null }];
    await moveWave(id, "blocked", "retry needs blocked or interrupted", [...(reproved === null ? [] : [reproved]), ...moved]);
  }
  await pokeWaveRunner(id, env);
  return { wave: (await lookWave(id)).view, commit, retried, refused };
}

/** Whether a wave blocked by gates gets its one automatic retry on a tip: the tip's first passing proof ended after the block. */
export function isRetryDue(fold: Pick<WaveFold, "stage" | "reason" | "spent">, tipProofs: readonly Pick<ProofView, "state" | "endedAt">[]): boolean {
  if (!isBlockedByGates(fold)) return false;
  const passedAt = tipProofs.flatMap((proof) => (proof.state === "passed" || proof.state === "flaky") && proof.endedAt !== null ? [proof.endedAt] : []);
  const firstPassedAt = passedAt.sort().at(0);
  return firstPassedAt !== undefined && firstPassedAt > fold.spent.since;
}

/**
 * Retries a wave blocked by gates through `retryWave` when the tip of one of `branches` (the branches it descends from)
 * is due (`isRetryDue`); a retry that did not end blocked again notes it to the supervisor. Resolves whether it retried.
 */
export async function retryOnGreenTarget(fold: WaveFold, branches: readonly string[], env: RunnerEnv, planSteps: RetryPlanSteps): Promise<boolean> {
  if (!isBlockedByGates(fold)) return false;
  for (const branch of branches) {
    const tip = await git(runCommand, fold.repo, ["rev-parse", "--verify", `refs/heads/${branch}^{commit}`]);
    if (!isRetryDue(fold, await proofsOfCommit(fold.repo, tip))) continue;
    const { wave } = await retryWave(fold.id, env, planSteps, false);
    if (wave.stage !== "blocked") await noteToSupervisor(fold.id, `${branch} at ${short(tip)} passed its gate proof: retried`, null, "retry");
    return true;
  }
  return false;
}
