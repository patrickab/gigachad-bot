/**
 * Waves that come after others (`after`, their upstreams): resolving the names `after` gives, the look at the waves a wave
 * waits for or builds on, a stalled or never-starting queued wave, the start of a queued wave, the sources of its central
 * branch (contracts central-sources and wave-sync-seams) and the pokes of the waves after one that moved on.
 * - A queued wave starts on the target's tip once every upstream is built (`WaveFold.isBuilt`). The upstreams' work comes in
 *   as sources (`waveSources`), which the wave's runner merges before the first task starts (`syncSources`, `wave-sync.ts`)
 * - No sources: a wave on a stack commit of an earlier release, a copy of its upstreams' changes, and an upstream that
 *   landed squashed. Merging the original commits beside such a copy would conflict; their work comes through the target
 * - `cutCentralBranch` moves only a central branch without work of the wave's own; `wave-proof-gate.ts` uses it to prove a
 *   wave's base again. Sources merged in are no such work: a wave whose `after` changed then is cut anew
 */
import { git, isAncestor, mergeTrees } from "../base/git.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { runCommand } from "../base/run.ts";
import type { CentralBranch, CentralSource } from "../central/central.ts";
import { errorText, FactoryError, oneLine, short } from "../base/util.ts";
import { waveCentral, type WaveFile, type WaveFold } from "./wave-record.ts";
import { appendWaveEvents, listWaves, readWave, liveWaveRunners, pokeWave, UnreadableWave } from "./wave-store.ts";
import { wavesAfter } from "./wave-views.ts";

type AfterLook = { waiting: string[]; stackedOn: string[]; never: string | null };

/**
 * A queued wave that can start and that nothing starts: every wave it names is built, and neither its
 * runner nor one of theirs lives (a built wave's runner died before it poked). It counts as interrupted; `waves.retry`
 * pokes it.
 */
export async function queueStalled(fold: WaveFold, look: AfterLook, running: boolean): Promise<boolean> {
  if (fold.stage !== "queued" || running || look.never !== null || look.waiting.length > 0) return false;
  for (const id of fold.after) if ((await liveWaveRunners(id)).length > 0) return false;
  return true;
}

/**
 * One walk over the waves `fold` names, in `after` order. `waiting`: those that keep a wave not started from starting
 * (not built); `stackedOn`: those it builds on that are not merged, for a started wave every one not merged;
 * `never`: why it can never start or merge (a named wave cancelled, or removed before it started), else null. A
 * removed wave counts as merged for a started wave: the removal guard lets only a merged wave go under it. `all`: the
 * waves a view read already (else each is read); only with it an unreadable named wave counts as not merged, else it throws.
 */
export async function afterLook(fold: WaveFold, all?: readonly WaveFile[]): Promise<AfterLook> {
  const waiting: string[] = [];
  const stackedOn: string[] = [];
  for (const id of fold.after) {
    const shown = short(id);
    let file = all?.find((candidate) => candidate.declaration.id === id);
    if (file === undefined) {
      try {
        file = await readWave(id);
      } catch (error) {
        if (all !== undefined && error instanceof UnreadableWave) {
          (fold.started ? stackedOn : waiting).push(id);
          continue;
        }
        if (!(error instanceof FactoryError && error.code === "not_found")) throw error;
        if (fold.started) continue;
        return { waiting, stackedOn, never: `it waits for wave ${shown}, which was removed: it can never start; waves.cancel or waves.remove it` };
      }
    }
    const named = file.fold;
    if (named.stage === "cancelled") {
      const never = fold.started
        ? `it is stacked on wave ${named.tag} (${shown}), which was cancelled: its branch holds that wave's change, which never merges`
        : `it waits for wave ${named.tag} (${shown}), which was cancelled: it can never start; waves.cancel or waves.remove it`;
      return { waiting, stackedOn, never };
    }
    if (named.stage === "merged") continue;
    if (fold.started || named.isBuilt) stackedOn.push(id);
    else waiting.push(id);
  }
  return { waiting, stackedOn, never: null };
}

/** Why a built wave waits: the waves `ids` it comes after have not merged. */
export function mergeWaitDetail(ids: readonly string[]): string {
  return `its tasks are done; it reviews once the waves it comes after merged: ${ids.map(short).join(", ")}`;
}

/** Records why the queued wave can never start (one `stage` event, still `queued`, once). True when it never can. */
export async function recordNeverStart(fold: WaveFold): Promise<boolean> {
  const { never } = await afterLook(fold);
  if (never === null) return false;
  await appendWaveEvents(fold.id, (now) => (now.stage === "queued" && now.detail !== never ? [{ kind: "stage", stage: "queued", reason: null, detail: never }] : null));
  return true;
}

/**
 * The wave's runner on a queued wave: when every wave it names is built it starts (its central branch moved to the
 * target's tip, then a `start` event with that commit as `base`), else it rests, recording why when it never can. Its
 * central branch holding commits of its own, or the move failing: `blocked`. Resolves with whether the wave moved on (look again).
 */
export async function startQueuedWave(id: string): Promise<boolean> {
  const { fold } = await readWave(id);
  if (fold.stage !== "queued") return true;
  if (await recordNeverStart(fold)) return false;
  const { waiting } = await afterLook(fold);
  if (waiting.length > 0) return false;
  let base: string;
  try {
    base = await cutCentralBranch(fold);
  } catch (error) {
    const detail = `its branch ${fold.branch} cannot start on ${fold.target}: ${oneLine(errorText(error))}; waves.retry`;
    return (await appendWaveEvents(id, (now) => (now.stage === "queued" ? [{ kind: "stage", stage: "blocked", reason: "infra", detail }] : null))) !== null;
  }
  await appendWaveEvents(id, (now) => (now.stage === "queued" ? [{ kind: "start", base }] : null));
  return true;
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
 * Whether all that the wave's branch holds beyond its target came from waves it comes or came after (`after` may have
 * changed since): their commits, and merges whose content is what git alone makes of their parents.
 */
async function holdsOnlyUpstreams(fold: WaveFold): Promise<boolean> {
  const { repo, branch, target } = fold;
  const foreign = [`^refs/heads/${target}`, ...(await everyUpstreamRef(fold)).map((ref) => `^${ref}`)];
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

/** The refs that still exist of every wave the wave was ever set to come after, whatever became of it. */
async function everyUpstreamRef({ id, repo }: WaveFold): Promise<string[]> {
  const { declaration, events } = await readWave(id);
  const changedAfters = events.flatMap((event) => (event.kind === "update" && event.key === undefined ? (event.after ?? []) : []));
  const refs: string[] = [];
  for (const upstreamId of new Set([...(declaration.after ?? []), ...changedAfters])) {
    const upstream = await foldUnlessRemoved(upstreamId);
    if (upstream === null) continue;
    const candidates = [`refs/heads/${upstream.branch}`, ...(upstream.merge?.ref === undefined ? [] : [upstream.merge.ref])];
    for (const ref of candidates) if (await isCommit(repo, ref)) refs.push(ref);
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
 * The upstreams whose branches the wave's branch follows beside its target: every built one, by its central branch while it
 * is open and by the ref that keeps its last commit once it merged. `waves`: the waves read already; a missing one is read.
 * An upstream that is not built, cancelled or removed, that landed squashed or whose ref is gone is left out.
 */
export async function waveSources(fold: WaveFold, waves: readonly WaveFile[] = []): Promise<CentralSource[]> {
  if (fold.after.length === 0 || (await isOnStackCommit(fold))) return [];
  const sources: CentralSource[] = [];
  for (const id of fold.after) {
    const upstream = waves.find(({ declaration }) => declaration.id === id)?.fold ?? (await foldUnlessRemoved(id));
    const ref = upstream === null ? null : await sourceRef(upstream);
    if (upstream !== null && ref !== null) sources.push({ id, label: `wave ${upstream.tag}`, ref });
  }
  return sources;
}

async function foldUnlessRemoved(id: string): Promise<WaveFold | null> {
  try {
    return (await readWave(id)).fold;
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return null;
    throw error;
  }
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
export async function centralWithSources(fold: WaveFold, waves?: readonly WaveFile[]): Promise<CentralBranch> {
  return { ...waveCentral(fold), sources: await waveSources(fold, waves) };
}

/**
 * Pokes every wave not final that names the wave `id`: a queued one that waited for this one last starts. A poke
 * that fails is left to the next one (`waves.retry`); the error is returned for the runner's log.
 */
export async function pokeQueuedAfter(id: string, env?: RunnerEnv): Promise<string[]> {
  const failures: string[] = [];
  for (const fold of wavesAfter(id, await listWaves({ scope: "open" }))) {
    await pokeWave(fold.id, env).catch((error: unknown) => failures.push(`wave ${short(fold.id)}: ${oneLine(errorText(error))}`));
  }
  return failures;
}

/**
 * The ids of the waves `after` names among `waves` (the repository's) on `wave.target`: an id or a unique prefix of
 * one, or a tag (the newest wave carrying it that is not cancelled). `wave`: the wave that waits (`id: ""` for one
 * being declared). The wave itself, a wave waiting for it (a cycle), a name no wave of the target carries, a
 * cancelled wave: `invalid`, the text starting with `action`.
 */
export function resolveAfter(raw: string[] | undefined, waves: readonly WaveFile[], wave: { id: string; tag: string; target: string }, action: string): string[] {
  if (raw === undefined) return [];
  const folds = waves.map((file) => file.fold).filter((fold) => fold.target === wave.target);
  const afterOf = (id: string) => folds.find((fold) => fold.id === id)?.after ?? [];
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
    if (found === undefined) throw new FactoryError("invalid", `${action}: after names "${name}", no wave of this repository on ${wave.target}`);
    if (found.id === wave.id) throw new FactoryError("invalid", `${action}: after names ${name}, the wave itself`);
    if (found.stage === "cancelled") throw new FactoryError("invalid", `${action}: after names wave ${found.tag} (${short(found.id)}), which is cancelled: the wave could never start`);
    const isCycle = wave.id !== "" && waitsForWave(found.id, new Set());
    if (isCycle) throw new FactoryError("invalid", `${action}: after names wave ${found.tag} (${short(found.id)}), which waits for this wave: they would wait for each other`);
    if (!ids.includes(found.id)) ids.push(found.id);
  }
  return ids;
}
