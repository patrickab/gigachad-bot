/**
 * The proof gate of a wave: its tasks start only once the gate proof of its base passed (`proofGate`). A wave that leaves
 * the queue proves the base it starts on (`proveBase`), and `waves.retry` proves a failed or interrupted base again on the
 * target's tip (`reproveWave`). A wave that starts or is retried on a base known red is blocked at once (`redBaseBlock`).
 * - The proofs themselves are `central-worktree/proof.ts`, which may not read wave records: `isWaveMerge` is handed to it
 * - A plan's landing is read in plan/, which lies above wave: `isPlanLanding` comes from the caller
 * - The branch move is the queue's `cutCentralBranch` (`wave-queue.ts`)
 * - A plan wave's target is its plan's central branch: its proof links the plan store's dependencies
 */
import { proofNeedsAttention, proofRests, proofView, proveCentral, type LandedCommits } from "../central-worktree/central.ts";
import type { RunnerEnv } from "../task/launch.ts";
import { errorText, FactoryError, oneLine, short } from "../base/util.ts";
import type { NewWaveEvent, WaveEvent, WaveFold } from "./wave-record.ts";
import { cutCentralBranch } from "./wave-queue.ts";
import { planNameOf, storeDependencies, waveMerges } from "./wave-store.ts";

type ProofEvent = Omit<Extract<WaveEvent, { kind: "proof" }>, "at">;

export type ProofGate = { state: "passed" } | { state: "running"; id: string } | { state: "failed"; detail: string };

/** Whether a wave's merge, however old, produced `commit`: its gates ran on that tree, so the commit is green without a proof. */
export async function isWaveMerge(repo: string, commit: string): Promise<boolean> {
  return (await waveMerges(repo)).some((merge) => merge.commit === commit);
}

/** Whether the wave's tasks may start: its gate proof (none, passed or flaky) passed, still runs, or failed. */
export async function proofGate(fold: Pick<WaveFold, "proof" | "target">): Promise<ProofGate> {
  if (fold.proof === undefined) return { state: "passed" };
  const proof = await proofView(fold.proof);
  if (!proofRests(proof)) return { state: "running", id: proof.id };
  if (!proofNeedsAttention(proof)) return { state: "passed" };
  const shown = `the gate proof ${short(proof.id)} of ${fold.target}`;
  if (proof.failing === null) return { state: "failed", detail: `${shown} was interrupted; waves.retry proves it again` };
  const { step, tail, log } = proof.failing;
  return { state: "failed", detail: `${shown} failed at ${step}: ${tail}\n(full output: ${log}); fix the target, then waves.retry` };
}

/** The event that blocks a wave as it starts or is retried on a base whose `proof` failed already; none while it runs, passed or is not needed. */
export async function redBaseBlock(fold: Pick<WaveFold, "proof" | "target">): Promise<NewWaveEvent[]> {
  const gate = await proofGate(fold);
  return gate.state === "failed" ? [{ kind: "stage", stage: "blocked", reason: "gates", detail: gate.detail }] : [];
}

/**
 * The retry of a wave whose gate proof failed or was interrupted: its still empty branch moves to the target's tip,
 * which is proven (`proveCentral`), also when known red if `provesRedAgain`. Resolves with the `proof` event for that
 * tip; null when its proof is fine.
 */
export async function reproveWave(fold: WaveFold, env: RunnerEnv, isPlanLanding: LandedCommits["isPlanLanding"], provesRedAgain: boolean): Promise<ProofEvent | null> {
  if (fold.proof === undefined || !proofNeedsAttention(await proofView(fold.proof))) return null;
  let tip: string;
  try {
    tip = await cutCentralBranch(fold);
  } catch (error) {
    throw new FactoryError("failed", `its branch ${fold.branch} cannot move to ${fold.target}: ${oneLine(errorText(error))}`);
  }
  return proveBase(fold, tip, env, isPlanLanding, provesRedAgain);
}

/**
 * Proves the target's commit `base` the wave's branch was just cut from; answers the `proof` event, without a proof when
 * the commit is known green, with its red one when known red and not `provesRedAgain`.
 */
export async function proveBase(fold: WaveFold, base: string, env: RunnerEnv, isPlanLanding: LandedCommits["isPlanLanding"], provesRedAgain = false): Promise<ProofEvent> {
  const dependencies = fold.plan === null ? null : { plan: planNameOf(fold.plan), dependencies: await storeDependencies(fold.plan) };
  const proof = await proveCentral(fold.repo, fold.target, base, fold.origin, env, { dependencies, isWaveMerge, isPlanLanding, provesRedAgain });
  return { kind: "proof", base, ...(proof === null ? {} : { proof }) };
}
