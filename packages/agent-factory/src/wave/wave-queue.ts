/**
 * What a wave does about the waves it waits for or builds on, its upstreams (`waveUpstreams`, `wave-links.ts`): the start of
 * a queued wave, one stalled in the queue, why a wave waits, the note on an upstream that was cancelled or deleted, the
 * sources of its central branch (contracts central-sources and wave-sync-seams), the pokes of the waves linked to one that
 * moved on, and the names a wave without goals gives in `after`.
 * - The caller looks the upstreams up once per look and hands them on; nothing here stores one or a reason to wait
 * - A queued wave starts on the target's tip, proven unless known green, once no upstream holds its start. The upstreams'
 *   work comes in as sources (`waveSources`), which the wave's runner merges before the first task starts (`syncSources`,
 *   `wave-sync.ts`)
 * - The `start` event of a wave that serves goals is appended under the plan-records lock, after a look under it that the
 *   goals are still in the plan and no link holds the start: who holds that lock may move a goal or change its links
 * - A queued wave whose goal left its plan (moved or purged) never starts: it is not stalled, nothing wakes it and its
 *   detail names the goal and `waves.cancel`
 * - An upstream that was cancelled or deleted holds the wave back like one not built: the wave keeps its work and waits
 * - No sources: a wave on a stack commit of an earlier release, a copy of its upstreams' changes, and an upstream that
 *   landed squashed. Merging the original commits beside such a copy would conflict; their work comes through the target
 * - `cutCentralBranch` moves only a central branch without work of the wave's own; `wave-proof-gate.ts` uses it to prove a
 *   wave's base again. Sources merged in are no such work: a wave whose upstreams changed then is cut anew
 */
import { git, isAncestor, mergeTrees } from "../base/git.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { runCommand } from "../base/run.ts";
import type { CentralBranch, CentralSource, LandedCommits } from "../central/central.ts";
import { errorText, FactoryError, oneLine, short } from "../base/util.ts";
import { requireBrainstorm, withPlanRecordsLock } from "../plan/brainstorm.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { servesGoals, upstreamsHolding, upstreamText, wavesLinkedTo, waveUpstreams, type WaveUpstream } from "./wave-links.ts";
import { proveBase } from "./wave-proof-gate.ts";
import { waveCentral, type NewWaveEvent, type WaveFile, type WaveFold } from "./wave-record.ts";
import { appendWaveEvents, listReadableWaves, listWaves, liveWaveRunners, pokeWave, readWave } from "./wave-store.ts";

/**
 * A queued wave that can start and that nothing starts: no upstream holds its start, and neither its runner nor one of
 * theirs lives (a built wave's runner died before it poked), and its goals are still in its plan. It counts as
 * interrupted; `waves.retry` pokes it.
 */
export async function queueStalled(fold: WaveFold, upstreams: readonly WaveUpstream[], running: boolean): Promise<boolean> {
  if (fold.stage !== "queued" || running || upstreamsHolding("start", upstreams).length > 0) return false;
  for (const { wave } of upstreams) if (wave !== null && (await liveWaveRunners(wave.id)).length > 0) return false;
  return (await goalsGoneFromPlan(fold)).length === 0;
}

/**
 * Why the wave waits now, as a sentence: the goals of a queued wave that left its plan, else the upstreams that hold back
 * its next step; null when neither does. `isWorkDone`: all its tasks are merged.
 */
export async function waveWaitDetail(fold: WaveFold, upstreams: readonly WaveUpstream[], isWorkDone: boolean): Promise<string | null> {
  const { stage } = fold;
  const goneGoals = stage === "queued" ? await goalsGoneFromPlan(fold) : [];
  if (goneGoals.length > 0) return `it cannot start: goal ${goneGoals.join(", ")} is no longer in its plan; waves.cancel ends it`;
  const isWaitingToReview = stage === "building" && isWorkDone;
  if (stage !== "queued" && !isWaitingToReview) return null;
  const holding = upstreamsHolding(stage === "queued" ? "start" : "merge", upstreams);
  if (holding.length === 0) return null;
  const names = holding.map(upstreamText).join("; ");
  return stage === "queued" ? `it starts once it can build on ${names}` : `its tasks are done; it reviews once merged: ${names}`;
}

/**
 * Tells the wave's supervisor of each upstream that was cancelled or deleted, once each: the wave waits for it and nothing
 * the factory does lets it go on.
 */
export async function noteLostUpstreams({ fold, events }: WaveFile, upstreams: readonly WaveUpstream[]): Promise<void> {
  const lost = upstreams.filter(({ state }) => state === "cancelled" || state === "deleted");
  const notedTexts = new Set(events.flatMap((event) => (event.kind === "note" ? [event.text] : [])));
  const newTexts = lost.map((upstream) => lostUpstreamText(fold, upstream)).filter((text) => !notedTexts.has(text));
  if (newTexts.length === 0) return;
  await appendWaveEvents(fold.id, newTexts.map((text) => ({ kind: "note", text, taskId: null, by: "upstream" })));
}

/** It names the upstream wave by its id too: a second wave of the goal that is cancelled is told again. */
function lostUpstreamText(fold: WaveFold, upstream: WaveUpstream): string {
  const id = upstream.wave === null ? "" : ` (${short(upstream.wave.id)})`;
  const replacement = upstream.state === "cancelled" ? "A new wave for that goal lets it go on, or " : "";
  const wayOut = servesGoals(fold) ? `${replacement}graph.apply removes the link` : "waves.update changes its after while none of its tasks started, waves.cancel ends it";
  return `Wave ${fold.tag} keeps its work and waits for ${upstreamText(upstream)}${id}. ${wayOut}.`;
}

/**
 * The wave's runner on a queued wave: when no upstream holds its start it starts (its central branch moved to the target's
 * tip, that tip proven unless known green, then a `start` event with it as `base`), else it rests, also when one of its
 * goals left the plan. Its central branch holding commits of its own, or the move failing: `blocked`. Resolves with
 * whether the wave moved on (look again); rejects with `busy`, the wave still queued, when `stop` aborts the wait for the
 * plan-records lock.
 */
export async function startQueuedWave(fold: WaveFold, upstreams: readonly WaveUpstream[], isPlanLanding: LandedCommits["isPlanLanding"], stop?: AbortSignal): Promise<boolean> {
  if (upstreamsHolding("start", upstreams).length > 0 || (await goalsGoneFromPlan(fold)).length > 0) return false;
  let startEvents: NewWaveEvent[];
  try {
    const base = await cutCentralBranch(fold);
    startEvents = [{ kind: "start", base }, await proveBase(fold, base, process.env, isPlanLanding)];
  } catch (error) {
    const detail = `its branch ${fold.branch} cannot start on ${fold.target}: ${oneLine(errorText(error))}; waves.retry`;
    await appendWaveEvents(fold.id, (now) => (now.stage === "queued" ? [{ kind: "stage", stage: "blocked", reason: "infra", detail }] : null));
    return true;
  }
  if (servesGoals(fold)) return startUnderPlanLock(fold, startEvents, stop);
  // Goals it was given meanwhile (`waves.update`) ask for the lock: the next look takes it.
  await appendWaveEvents(fold.id, (now) => (now.stage === "queued" && !servesGoals(now) ? startEvents : null));
  return true;
}

/** Appends `startEvents` to the queued wave unless a goal left its plan or a link holds its start by now; answers as `startQueuedWave`. */
async function startUnderPlanLock({ id, plan }: WaveFold, startEvents: NewWaveEvent[], stop: AbortSignal | undefined): Promise<boolean> {
  // Only a wave of a plan serves goals; its upstreams were read through that plan.
  const { brainstormRepo } = (await readPlanState(plan!))!;
  const startIfFree = async (): Promise<boolean> => {
    const { fold } = await readWave(id);
    const isHeld = upstreamsHolding("start", await waveUpstreams(fold)).length > 0;
    if (isHeld || (await goalsGoneFromPlan(fold)).length > 0) return false;
    await appendWaveEvents(id, (now) => (now.stage === "queued" ? startEvents : null));
    return true;
  };
  return withPlanRecordsLock(brainstormRepo, startIfFree, stop);
}

/** The goals the wave serves that are no longer in its plan. */
export async function goalsGoneFromPlan(fold: WaveFold): Promise<string[]> {
  if (!servesGoals(fold)) return [];
  const { brainstormRepo, planName } = (await readPlanState(fold.plan!))!;
  const goals = await requireBrainstorm(brainstormRepo).logs.specification.query((goal) => goal.plan_name === planName);
  const goalIds = new Set(goals.map((goal) => goal.id));
  return fold.specifications!.filter((id) => !goalIds.has(id));
}

/**
 * Moves the wave's central branch to the target's tip and resolves with that commit. Throws when the branch holds commits
 * of its own, beyond its base, the target and the upstreams merged into it (`holdsOnlyUpstreams`), or the move fails.
 */
export async function cutCentralBranch(fold: WaveFold): Promise<string> {
  const { repo, branch, target } = fold;
  const tip = await git(runCommand, repo, ["rev-parse", "--verify", `refs/heads/${target}^{commit}`]);
  // Still empty: its tip is its base (off the target: a stack commit of an earlier release) or on the target.
  const isAtBase = (await git(runCommand, repo, ["rev-parse", "--verify", `refs/heads/${branch}^{commit}`])) === fold.base;
  const isOnTarget = isAtBase || (await runCommand(["git", "merge-base", "--is-ancestor", branch, tip], { cwd: repo })).exitCode === 0;
  const isEmpty = isOnTarget || (await holdsOnlyUpstreams(fold));
  if (!isEmpty) throw new Error(`it holds commits ${target} lacks`);
  await git(runCommand, repo, ["branch", "--force", branch, tip]);
  return tip;
}

/**
 * Whether all that the wave's branch holds beyond its target came from other waves: their commits, and merges whose content
 * is what git alone makes of their parents. Any other wave counts: that a link was removed meanwhile is recorded nowhere.
 */
async function holdsOnlyUpstreams(fold: WaveFold): Promise<boolean> {
  const { repo, branch, target } = fold;
  const foreign = [`^refs/heads/${target}`, ...(await otherWavesRefs(fold)).map((ref) => `^${ref}`)];
  const commits = await git(runCommand, repo, ["rev-list", "--parents", `refs/heads/${branch}`, ...foreign]);
  for (const line of commits.split("\n").filter(Boolean)) {
    const [commit = "", ours, theirs, ...others] = line.split(" ");
    const isMergeOfTwo = ours !== undefined && theirs !== undefined && others.length === 0;
    if (!isMergeOfTwo) return false;
    const merge = await mergeTrees(runCommand, repo, null, ours, theirs);
    const isUntouched = merge.conflicts.length === 0 && merge.tree === (await git(runCommand, repo, ["rev-parse", `${commit}^{tree}`]));
    if (!isUntouched) return false;
  }
  return true;
}

/** The refs that still exist of the repository's other waves; of one that cannot be read none, so its commits count as the wave's own. */
async function otherWavesRefs({ id, repo }: WaveFold): Promise<string[]> {
  const { waves } = await listReadableWaves({ repo, scope: "all" });
  const refs: string[] = [];
  for (const { fold: other } of waves.filter(({ fold }) => fold.id !== id)) {
    const ref = other.merge?.ref ?? `refs/heads/${other.branch}`;
    if (await isCommit(repo, ref)) refs.push(ref);
  }
  return refs;
}

/** Whether the wave's branch was cut from a stack commit of an earlier release: a commit off its target, or one git dropped since. */
export async function isOnStackCommit({ repo, base, target }: WaveFold): Promise<boolean> {
  if (!(await isCommit(repo, base))) return true;
  return !(await isAncestor(runCommand, repo, base, `refs/heads/${target}`));
}

async function isCommit(repo: string, revision: string): Promise<boolean> {
  const { exitCode } = await runCommand(["git", "rev-parse", "--verify", "--quiet", `${revision}^{commit}`], { cwd: repo });
  return exitCode === 0;
}

/**
 * The upstreams whose branches the wave's branch follows beside its target: every built one of its repository, of any plan,
 * by its central branch while it is open and by the ref that keeps its last commit once it merged. `upstreams`: those of
 * the caller's look, else they are read. One that is not built, cancelled or removed, that landed squashed or whose ref is
 * gone is left out.
 */
export async function waveSources(fold: WaveFold, upstreams?: readonly WaveUpstream[]): Promise<CentralSource[]> {
  const candidates = (upstreams ?? (await waveUpstreams(fold))).filter(({ isSameRepository }) => isSameRepository);
  if (candidates.length === 0 || (await isOnStackCommit(fold))) return [];
  const sources: CentralSource[] = [];
  for (const { wave } of candidates) {
    const ref = wave === null ? null : await sourceRef(wave);
    if (wave !== null && ref !== null) sources.push({ id: wave.id, label: `wave ${wave.tag}`, ref });
  }
  return sources;
}

/** The ref by which `upstream`'s commits come in, null when they come through the target or not at all. */
async function sourceRef({ repo, branch, stage, isBuilt, merge }: WaveFold): Promise<string | null> {
  if (!isBuilt || stage === "cancelled") return null;
  if (stage !== "merged") {
    const ref = `refs/heads/${branch}`;
    return (await isCommit(repo, ref)) ? ref : null;
  }
  if (merge?.ref === undefined || !(await isCommit(repo, merge.ref))) return null;
  const isLandedWithHistory = await isAncestor(runCommand, repo, merge.ref, merge.to);
  return isLandedWithHistory ? merge.ref : null;
}

/** The wave's central branch with its sources, as a sync or a look at its own change takes it. */
export async function centralWithSources(fold: WaveFold, upstreams?: readonly WaveUpstream[]): Promise<CentralBranch> {
  return { ...waveCentral(fold), sources: await waveSources(fold, upstreams) };
}

/**
 * Pokes every wave not final that has `fold` as an upstream, of any plan: a queued one that waited for this one last
 * starts. A poke that fails is left to the next one (`waves.retry`); the error is returned for the runner's log.
 */
export async function pokeLinkedWaves(fold: WaveFold, env?: RunnerEnv): Promise<string[]> {
  const failures: string[] = [];
  for (const { id } of await wavesLinkedTo(fold, await listWaves({ scope: "open" }))) {
    await pokeWave(id, env).catch((error: unknown) => failures.push(`wave ${short(id)}: ${oneLine(errorText(error))}`));
  }
  return failures;
}

/** After an upstream of the wave `id` was cancelled: its live runner looks and notes that itself, for a wave without one it is noted here. */
export async function tellOfLostUpstream(id: string, env: RunnerEnv | undefined): Promise<void> {
  if ((await liveWaveRunners(id)).length > 0) {
    await pokeWave(id, env);
    return;
  }
  const wave = await readWave(id);
  await noteLostUpstreams(wave, await waveUpstreams(wave.fold));
}

/**
 * The ids of the waves `after` names among `waves` (the repository's) on `wave.target` and of the wave's own plan (without
 * one: of none), so that no loop between plans gets past the check of the goals' links: an id or a unique prefix of one, or
 * a tag (the newest wave carrying it that is not cancelled). `wave`: the wave that waits (`id: ""` for one being declared).
 * The wave itself, a wave waiting for it (a cycle), a name no such wave carries, a cancelled wave: `invalid`, the text
 * starting with `action`.
 */
export function resolveAfter(raw: string[] | undefined, waves: readonly WaveFile[], wave: Pick<WaveFold, "id" | "tag" | "plan" | "target">, action: string): string[] {
  if (raw === undefined) return [];
  const folds = waves.map((file) => file.fold).filter((fold) => fold.target === wave.target && fold.plan === wave.plan);
  // A wave of goals waits for waves of goals alone, never for one that names its upstreams.
  const afterOf = (id: string) => folds.find((fold) => fold.id === id && !servesGoals(fold))?.after ?? [];
  const waitsForWave = (id: string, seen: Set<string>): boolean => {
    if (seen.has(id)) return false;
    seen.add(id);
    return afterOf(id).some((name) => name === wave.id || waitsForWave(name, seen));
  };
  const ids: string[] = [];
  for (const item of raw) {
    const name = item.trim();
    if (name === "") throw new FactoryError("invalid", `${action}: after must name waves by tag or id, not by an empty string`);
    if (name === wave.tag) throw new FactoryError("invalid", `${action}: after names ${name}, the wave itself`);
    let found = folds.find((fold) => fold.id === name);
    if (found === undefined) found = folds.filter((fold) => fold.tag === name && fold.stage !== "cancelled").at(-1);
    if (found === undefined) {
      const matches = folds.filter((fold) => fold.id.startsWith(name));
      if (matches.length > 1) throw new FactoryError("invalid", `${action}: after names "${name}", which matches ${matches.length} waves, give more of the id`);
      found = matches[0];
    }
    if (found === undefined) throw new FactoryError("invalid", `${action}: after names "${name}", no wave of this repository on ${wave.target} ${wave.plan === null ? "without a plan" : `of its plan ${wave.plan}`}`);
    if (found.id === wave.id) throw new FactoryError("invalid", `${action}: after names ${name}, the wave itself`);
    if (found.stage === "cancelled") throw new FactoryError("invalid", `${action}: after names wave ${found.tag} (${short(found.id)}), which is cancelled: the wave could never start`);
    const isCycle = wave.id !== "" && waitsForWave(found.id, new Set());
    if (isCycle) throw new FactoryError("invalid", `${action}: after names wave ${found.tag} (${short(found.id)}), which waits for this wave: they would wait for each other`);
    if (!ids.includes(found.id)) ids.push(found.id);
  }
  return ids;
}
