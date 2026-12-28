/**
 * Runs the detached runners a test starts inside the test process: booting one costs up to a second of CPU, far more than its work.
 * - The land and review of a workspace, a wave, a plan's architect, a repository's planner, a gate proof and the sync of a moved target do their real work; the test process holds their locks
 * - A task's runner is a stand-in: it notes the prompt and records the states a coder would rest in; no pi-slot, no work
 * - Every other process (git, a gate's command) stays real; `isolated` gives a
 *   test the real runners too, which one of a process's stop, death or handover needs
 * - `lockRunner` never finds a runner in the test process: wait with `ended`, not on `liveWaveRunners`, and never stop one
 * - A runner that does not end fails the test that left it, by name, and is then forgotten: later tests do not wait for it
 * - Two waves run beside each other only while neither reviews nor merges: that state is the process's (`wave-process.ts`)
 *
 * Use it when a test needs the runner's work done; `wave/stand-in-runners-test-kit.ts` when a runner only has to be there.
 */
import { afterEach, beforeEach, spyOn } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import * as locks from "../base/lock.ts";
import * as spawns from "../base/spawn.ts";
import { errorText } from "../base/util.ts";
import { proveAndWake } from "../wave/gates-prove-runner.ts";
import { waveFinal } from "../wave/wave-record.ts";
import { pokeWave, readWave, waveDir, wavePokePath } from "../wave/wave-store.ts";
import { syncMovedTarget } from "./target-moved-runner.ts";
import { landWithFullRun } from "./workspace-full-run.ts";
import { landWorkspace } from "./workspace-land.ts";
import { runWorkspaceReview } from "./workspace-review-runner.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";

/** How long a runner has to end after its test: only one a failed test left waiting takes this long. */
const END_WAIT_MS = 20_000;
/** How soon a wave's run still going is ended again: one in the middle of a step writes its removed folder anew. */
const END_REPEAT_MS = 200;

const START = "/factory start ";
const REVIEWED = "/factory reviewed ";

type RunnerStart = Parameters<typeof locks.startRunner>[0];
type RunnerMain = (start: RunnerStart, args: string[]) => Promise<unknown>;

/** The main of a job (`runJob`): it gives the lock up once its work ended. */
const jobMain = (work: (id: string) => Promise<void>): RunnerMain => async ({ lock }, [id]) => {
  try {
    await work(id);
  } finally {
    await locks.unlockFile(lock);
  }
};

const RUNNER_MAINS: Record<string, RunnerMain> = {
  "workspace-land-runner.ts": jobMain((id) => landWithFullRun(id, () => landWorkspace(id, process.env), process.env)),
  "workspace-review-runner.ts": jobMain(runWorkspaceReview),
  "gates-prove-runner.ts": jobMain(proveAndWake),
  // Loaded by the tests that start waves only: it brings the whole factory with it.
  "wave-runner.ts": async (_start, [id]) => (await import("../wave/wave-runner.ts")).runWave(id),
  // Loaded by the tests that approve a plan with an architect only.
  "architect-runner.ts": (start, [store, origin]) =>
    jobMain(async (id) => (await import("../plan/architect-runner.ts")).runArchitectJob(id, origin || null))(start, [store]),
  // Loaded by the tests that start a planner only.
  "planner-runner.ts": jobMain(async (repo) => (await import("../plan/planner-runner.ts")).runPlannerJob(repo)),
};

export interface InProcessRunners {
  /** Until the test ends, runners start as the real detached processes. */
  isolated(): void;
  /** Resolves once every runner started in the test process ended. */
  ended(): Promise<void>;
}

/** Registers the hooks; call it BEFORE the file's fixture: its runners end before the fixture restores the environment. */
export function useInProcessRunners(): InProcessRunners {
  const { startRunner: startDetached } = locks;
  const { spawnDetached } = spawns;
  /** Each runner still going, with its name and arguments. */
  const running = new Map<Promise<void>, string>();
  /** Per wave run in the test process, what ends it early. */
  const waveEnds = new Set<() => void>();
  let isIsolated = false;

  const ended = async (): Promise<void> => {
    while (running.size > 0) await Promise.all(running.keys());
  };

  const run = (name: string, args: readonly string[], work: Promise<unknown>): void => {
    const settled: Promise<void> = work
      .then(() => undefined)
      .catch((error: unknown) => console.error(`${name}: ${errorText(error)}`))
      .finally(() => running.delete(settled));
    running.set(settled, [name, ...args].join(" "));
  };

  const startInProcess = async (start: RunnerStart): Promise<void> => {
    const [entry, ...args] = start.argv;
    const name = basename(entry);
    if (!isIsolated && name === "runner.ts") return standInTaskRun(start, args);
    const main = RUNNER_MAINS[name];
    if (isIsolated || main === undefined) return startDetached(start);
    // The spawn of a real runner creates its log.
    appendFileSync(start.log, "");
    if (name === "wave-runner.ts") waveEnds.add(waveEnd(args[0]));
    run(name, args, main(start, args));
  };

  const spawnInProcess = async (...spawned: Parameters<typeof spawnDetached>): Promise<number | undefined> => {
    const [, entry, repo, target, origin] = spawned[0];
    const name = basename(entry);
    if (isIsolated || name !== "target-moved-runner.ts") return spawnDetached(...spawned);
    run(name, [repo, target], syncMovedTarget(repo, target, origin));
    return process.pid;
  };

  let undoSpies: () => void;
  beforeEach(() => {
    isIsolated = false;
    const spies = [spyOn(locks, "startRunner").mockImplementation(startInProcess), spyOn(spawns, "spawnDetached").mockImplementation(spawnInProcess)];
    undoSpies = () => spies.forEach((spy) => spy.mockRestore());
  });
  afterEach(async () => {
    const deadline = Date.now() + END_WAIT_MS;
    try {
      do {
        for (const end of waveEnds) end();
        await Promise.race([ended(), Bun.sleep(END_REPEAT_MS)]);
      } while (running.size > 0 && Date.now() < deadline);
      if (running.size > 0) throw new Error(`still running in the test process ${END_WAIT_MS} ms after their test: ${[...running.values()].join(", ")}`);
    } finally {
      running.clear();
      waveEnds.clear();
      undoSpies();
    }
  });
  return { isolated: () => void (isIsolated = true), ended };
}

/** Ends the wave's run in the test process: a runner whose wave was removed has nothing left to drive. */
function waveEnd(id: string): () => void {
  const [dir, poke] = [waveDir(id), wavePokePath(id)];
  return () => {
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
    if (existsSync(dirname(poke))) writeFileSync(poke, "");
  };
}

/** One run of a task's runner as the session shows it: the prompt noted, the states of the command. */
async function standInTaskRun({ lock, vars }: RunnerStart, args: string[]): Promise<void> {
  const [, sessionDir, sessionId, , , message] = args;
  const note = (kind: string, value: unknown) => appendFileSync(process.env.FAKE_PI_LOG as string, `${kind} ${JSON.stringify(value)}\n`);
  mkdirSync(sessionDir, { recursive: true });
  const existing = readdirSync(sessionDir).find((file) => file.endsWith(`_${sessionId}.jsonl`));
  const session = join(sessionDir, existing ?? `2026-01-01T00-00-00-000Z_${sessionId}.jsonl`);
  const append = (entry: object) => appendFileSync(session, `${JSON.stringify(entry)}\n`);
  const custom = (customType: string, data: object) => append({ type: "custom", customType, timestamp: new Date().toISOString(), data });
  if (existing === undefined) append({ type: "session", version: 3, id: sessionId, cwd: sessionDir });
  note("prompt", message);
  if (message.startsWith(START)) custom("factory-task", { mainBranch: "main", ...(JSON.parse(message.slice(START.length)) as object) });
  for (const state of standInStates(message)) custom("factory-state", { state, round: 1, reason: "stand-in" });
  await locks.unlockFile(lock);
  const wave = vars?.[AGENT_VALUE.taskWave];
  // As the real runner: a wave that ended is not poked.
  if (wave !== undefined && !waveFinal((await readWave(wave)).fold.stage)) await pokeWave(wave);
}

/**
 * The states a run of `message` records; a rejected review rests `blocked`, not `reviewing`: the stand-in fixes nothing a next round could review.
 */
function standInStates(message: string): string[] {
  if (message.startsWith(START)) return ["running", process.env.FAKE_PI_START_END ?? "blocked"];
  const review = message.startsWith(REVIEWED) ? (JSON.parse(message.slice(REVIEWED.length)) as { review: { approved: boolean } | null }).review : undefined;
  const isApproved = review === null || review?.approved === true;
  return isApproved ? ["merging", "done"] : ["running", "blocked"];
}
