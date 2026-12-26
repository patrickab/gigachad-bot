/**
 * `bun gates-prove-runner.ts <proof id>`: the detached runner of one gate proof (`central-worktree/proof.ts`), which then wakes
 * whom its end concerns.
 * - Its end, failing too, pokes the waves waiting for it and the ended wave of a plan on its branch: a landing waits
 *   for it (`landPlan`), however long ago the plan's waves ended
 * - A passing end pokes the repository's waves blocked by gates: their runner retries one whose target tip it proved
 * - A passing end syncs the worktrees that land on its branch (`targetMoved`)
 * - A failed poke is only logged; a proof stopped by a signal has no end and wakes nobody
 */
import { runJob } from "../base/job.ts";
import { errorText, short } from "../base/util.ts";
import { proofKind, runProof, targetMoved, type EndedProof } from "../central-worktree/central.ts";
import { isBlockedByGates, waveFinal, type WaveFile } from "./wave-record.ts";
import { listWaves, pokeWave } from "./wave-store.ts";

const STOP_SIGNALS = ["SIGTERM", "SIGINT"] as const;

/** Runs the proof `id` until a signal stops it, then wakes whom its end concerns; a signal that comes after the end stops nothing. */
export async function proveAndWake(id: string): Promise<void> {
  const stop = new AbortController();
  const onSignal = () => stop.abort();
  for (const signal of STOP_SIGNALS) process.on(signal, onSignal);
  try {
    const proof = await runProof(id, stop.signal);
    if (proof !== null) await wakeConcerned(id, proof);
  } finally {
    // In a test the process goes on: it has to end on these signals again.
    for (const signal of STOP_SIGNALS) process.off(signal, onSignal);
  }
}

async function wakeConcerned(id: string, proof: EndedProof): Promise<void> {
  const isPassed = proof.state !== "failing";
  const waves = await listWaves({ repo: proof.repo, scope: "all" });
  await pokeConcernedWaves(id, isPassed, waves);
  await pokeEndedPlans(id, proof.branch, waves);
  if (isPassed) await targetMoved(proof.repo, proof.branch);
}

async function pokeConcernedWaves(id: string, isPassed: boolean, waves: WaveFile[]): Promise<void> {
  for (const { fold } of waves) {
    const waitsForProof = !waveFinal(fold.stage) && fold.proof === id;
    // Which of them descends from the proven branch only its runner knows: a plan's target lies above wave.
    const mayBeCured = isPassed && isBlockedByGates(fold);
    if (waitsForProof || mayBeCured) await pokeFromProof(id, fold.id);
  }
}

/**
 * One ended wave per plan whose central branch is `branch`: its runner lands the plan whose landing waited for this
 * proof, or declares the plan's fix wave when it failed. A plan's wave targets the plan's central branch (`declareWave`).
 */
async function pokeEndedPlans(id: string, branch: string, waves: WaveFile[]): Promise<void> {
  const pokedPlans = new Set<string>();
  for (const wave of waves) {
    const store = wave.declaration.plan;
    if (!store || pokedPlans.has(store) || !waveFinal(wave.fold.stage)) continue;
    if (wave.declaration.target !== branch) continue;
    pokedPlans.add(store);
    await pokeFromProof(id, wave.fold.id);
  }
}

async function pokeFromProof(id: string, waveId: string): Promise<void> {
  await pokeWave(waveId).catch((error: unknown) => {
    console.error(`${new Date().toISOString()} proof ${short(id)}: poking wave ${short(waveId)} failed: ${errorText(error)}`);
  });
}

if (import.meta.main) {
  const id = process.argv[2] ?? "";
  await runJob(proofKind, id, () => proveAndWake(id));
}
