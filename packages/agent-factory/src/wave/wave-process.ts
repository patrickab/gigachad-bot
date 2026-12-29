/**
 * What the wave runner process's steps share: its `CommandRunner` and stop flag, the log, stage changes, the held
 * review pi-slot and its background jobs. Imported only by the runner's modules (the plan stage in plan/ among them): its state is the process's.
 * - A stage change is a compare-and-append on the stage it left: a `waves.add` that came first wins
 * - Background jobs: at most one orchestrator turn, one start of the map update and one review per task at a time (reviews
 *   of different tasks run together, queued only at the cap on reading folders); the runner awaits them before it ends
 * - A turn and a task review hold their wave in `building` (`isWaveHeldByJob`), the map update does not
 */
import { writeFile } from "node:fs/promises";
import { errorText, withoutPaths } from "../base/util.ts";
import { loadTaskFiles } from "../base/config.ts";
import { abortLeftoverRebase, git } from "../base/git.ts";
import { acquireSlot, type PiSlot, type SlotLease } from "../pool/pi-slots.ts";
import { type ReviewEachDeps } from "./review-each.ts";
import { CommandRunner } from "../base/run.ts";
import type { WaveDeclaration, WaveReason, WaveStage } from "../answers.ts";
import { waveFinal, type NewWaveEvent, type WaveFold } from "./wave-record.ts";
import { appendWaveEvents, wavePokePath, waveSlotDependencies } from "./wave-store.ts";
import { recordWaveKept } from "./wave-kept.ts";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";

/** How often the wait looks for the poke marker, which costs one stat. */
export const MARKER_POLL_MS = 50;

/** What one look at the wave asks for next: another look now, a wait for a poke, or the end (the wave rests). */
export type Next = "again" | "wait" | "rest";

export const runner = new CommandRunner();

export let stopping = false;

/** Aborted when the runner stops: the launch of a task in progress is undone, no further one starts. */
export const stopped = new AbortController();

/** The lease of the wave's review folder; null while the wave's reviewer runs (`review`) and outside reviewing and merging. */
let reviewLease: SlotLease | null = null;

export function log(id: string, text: string): void {
  console.error(`${new Date().toISOString()} wave ${id.slice(0, 8)}: ${text}`);
}

/** A stage change: where to, why, and the events that go before its `stage` event. `built`: that event says the wave is built. */
export type StageChoice = { to: WaveStage; reason: WaveReason | null; detail: string | null; events: NewWaveEvent[]; built?: true };

/** Chooses a stage change from the wave's fold read under its log lock. */
export type Chooser = (now: WaveFold) => StageChoice;

export function choice(to: WaveStage, reason: WaveReason | null, detail: string | null = null, events: NewWaveEvent[] = []): Chooser {
  return () => ({ to, reason, detail, events });
}

/** Whether `choose` lands the merge of the step at `fold`; `merge`'s choosers do not look at the fold they get. */
export const landed = (fold: WaveFold, choose: Chooser | null) => fold.stage === "merging" && choose?.(fold).to === "merged";

/**
 * The one stage change of the runner: a compare-and-append on `from` (`appendWaveEvents`), the change chosen under the
 * log lock so nothing appended meanwhile makes it stale. Resolves with the recorded choice, null when none (no
 * chooser, the wave left `from`, the runner stops). Its two rules:
 * - a stopping runner records nothing but a landed merge: a step the stop cut short (a killed gate, an aborted
 *   reviewer or launch) says nothing about the wave
 * - the detail is stored without paths (`pathFree`, invariant 10)
 */
export async function moveStage(fold: WaveFold, from: WaveStage, choose: Chooser | null): Promise<StageChoice | null> {
  if (choose === null) return null;
  const { id } = fold;
  if (stopping && !landed(fold, choose)) {
    log(id, `stopping: leaving ${from} is not recorded, the wave stays ${from}`);
    return null;
  }
  let chosen: StageChoice | null = null;
  const written = await appendWaveEvents(id, (now) => {
    if (now.stage !== from) return null;
    const made = choose(now);
    chosen = { ...made, detail: made.detail === null ? null : pathFree(fold, made.detail) };
    const { to, reason, detail, events, built } = chosen;
    return [...events, { kind: "stage", stage: to, reason, ...(detail === null ? {} : { detail }), ...(built === undefined ? {} : { built }) }];
  });
  const recorded = written === null ? null : (chosen as StageChoice | null);
  if (recorded === null) log(id, `left ${from} meanwhile: the stage change is not recorded`);
  else log(id, `${from} -> ${recorded.to}${recorded.reason ? ` (${recorded.reason})` : ""}${recorded.detail === null ? "" : `: ${recorded.detail}`}`);
  if (recorded !== null && waveFinal(recorded.to) && !(await recordWaveKept(id))) log(id, "the kept record waits: a thread's transcript is out of reach");
  return recorded;
}

/**
 * `detail` as the stage event stores it: no path (invariant 10). The held review folder is named by its wave, a path in
 * the repository is made relative, any other absolute path is `<path>`; the text with its paths goes to the log.
 */
function pathFree(declaration: WaveDeclaration, detail: string): string {
  const reviewFolderNamed = reviewLease === null ? detail : detail.split(reviewLease.slot.dir).join(`the review folder of wave ${declaration.id.slice(0, 8)}`);
  const relative = reviewFolderNamed
    .split(`${declaration.repo}/`)
    .join("")
    .split(declaration.repo)
    .join("the repository");
  // The wave log has no slash commands: a single-segment path (`/workspace`) goes too.
  const named = withoutPaths(relative).replace(/(^|[\s'"`(=])\/[^\s'"`),;/]+(?=$|[\s'"`),;])/g, "$1<path>");
  if (named !== detail) log(declaration.id, `with its paths: ${detail}`);
  return named;
}

/** The rules of the target's tip. */
export async function targetConfig(declaration: WaveDeclaration, root: string) {
  const tip = await git(runner.cleanup, root, ["rev-parse", `refs/heads/${declaration.target}`]);
  return loadTaskFiles(runner.cleanup, root, tip);
}

/**
 * The review folder: the pi-slot this process holds for the wave, else one leased on the wave's central branch. Null when the
 * runner stops or the step is cancelled while queued. A rebase a dead run left in progress is aborted. No agent runs in it. Its gates see the
 * wave's cross-repository dependencies.
 */
export async function holdReviewSlot(fold: WaveFold): Promise<PiSlot | null> {
  if (reviewLease !== null) return reviewLease.slot;
  const lease = await acquireSlot({ repo: fold.repo, checkout: { branch: fold.branch }, dependencies: waveSlotDependencies(fold), owner: { kind: "wave", id: fold.id }, stop: () => stopping || runner.cancelled, saveDeadHolderWork: saveDeadTaskWork });
  if (lease === null) return null;
  reviewLease = lease;
  await abortLeftoverRebase(runner.cleanup, lease.slot.dir);
  return lease.slot;
}

/** Releases the held review folder, its HEAD detached so the central branch is free; idempotent. */
export async function releaseReviewSlot(): Promise<void> {
  const lease = reviewLease;
  reviewLease = null;
  await lease?.release();
}

/** Stops the process's steps: the stop flag, the running agents' signal and the running commands. */
export function stopRunner(): void {
  stopping = true;
  stopped.abort();
  runner.cancel();
}

/** What runs in the runner's background beside its looks: the orchestrator turn, a task's review (`reviewJob`), the start of the map update. */
type JobKind = "turn" | "map-update" | `review:${string}`;

/** The background job of the review of the task `taskId`. */
export const reviewJob = (taskId: string): JobKind => `review:${taskId}`;

const jobs = new Map<JobKind, Promise<void>>();

/** Whether a background job runs whose outcome the wave acts on: any but the map update. */
export function isWaveHeldByJob(): boolean {
  return [...jobs.keys()].some((kind) => kind !== "map-update");
}

/** Whether the background job `kind` runs; without `kind`, whether any does. */
export function isJobRunning(kind?: JobKind): boolean {
  return kind === undefined ? jobs.size > 0 : jobs.has(kind);
}

/**
 * Runs `job` in the background unless the job `kind` runs or the runner stops. A job that answers true changed what
 * the next look acts on: it pokes the wave, so the runner looks again at once. A job that throws is logged and pokes
 * nothing: the next look after the poll picks it again, as a failed step would.
 */
export function runInBackground(id: string, kind: JobKind, job: () => Promise<boolean>): void {
  if (stopping || jobs.has(kind)) return;
  const run = async () => {
    let isChanged = false;
    try {
      isChanged = await job();
    } catch (error) {
      log(id, `${kind}: ${errorText(error)}`);
    }
    // Gone from the jobs before the poke: the look it causes may start the next one.
    jobs.delete(kind);
    if (isChanged && !stopping) await writeFile(wavePokePath(id), "", "utf8");
  };
  jobs.set(kind, run());
}

/** Waits for the running background jobs: a stopping runner ends only after them, no pi-slot lease outlives it. */
export async function settleJobs(): Promise<void> {
  await Promise.all(jobs.values());
}

/** The review queue's process-wide part (`review-each.ts`). */
export const reviewEachDeps: Omit<ReviewEachDeps, "log" | "env"> = {
  exec: (argv, options) => runner.run(argv, options),
  cleanup: runner.cleanup,
  cancelled: () => stopping || runner.cancelled,
  delivered: new Map(),
};
