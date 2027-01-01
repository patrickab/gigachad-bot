/**
 * A wave's files and runner: its log with the kept fold, the per-repository index, the markers, the plan-store scans
 * and the poke that makes its runner look at it again. The fold itself is `wave-record.ts`.
 * - A wave's home holds what stays after a removal: `wave.jsonl`, `reviews/`, `sessions/`; `wavesDir()` holds what
 *   runs: the link `wavesDir()/<id>` to the home (`wavePath` reads the log through it), the runner's log `<id>.log`
 *   (not the wave's log), lock, the change marker and the poke marker
 * - One log of the record primitive (`memory-store`'s log) per wave: only `event` actions, seq 1 the declaration,
 *   every later one a wave event
 * - The state is the log's kept fold (`WAVE_FOLD`: `{ declaration, fold }`), which memory-store writes beside the log
 *   under the log's own lock and rebuilds when it lags the log: readers never fold. The task states join it in the views
 * - `appendWaveEvents` is a compare-and-append (`Log.appendWith`): appends never interleave, and a line cut short by a
 *   crash is skipped by the primitive's reads
 * - Events and texts are most of what a wave's files hold: `listWavesByStore` answers open waves without their events and
 *   ended ones by a few fields (`WaveDigest`); who decides from more reads the wave in full then
 * - A log this release cannot fold (an event kind of a newer one) throws `UnreadableWave`: `readWave` and `listWaves`
 *   pass it on, so nothing decides on a listing that lacks a wave; `listReadableWaves` and `sessionWaveFolds`, for
 *   views only, leave the wave out and name it
 * - Per repository an index of its waves, `wavesDir()/index/<repo>.json`: open ones null, final ones the time of their
 *   latest event, kept `RECENT_WAVES_MS` from it; `listWaves` reads it instead of every wave ever written. Updated after an append, under its
 *   own lock, never under the log's
 * - `wavesDir()/index/origins.jsonl` keeps the origin of every wave `sessionWaveFolds` read once, `ended.jsonl` beside it
 *   what `waveMerges` answers of every final wave: neither changes any more. Both are only caches, filled by each lookup
 *   without a lock (`keptFacts`): a wave twice in one does no harm, one missing from it is read again, and only waves
 *   still linked from `wavesDir()` are taken from it
 * - `plan-waves-<version>.jsonl` beside them keeps the ended waves of `listWavesByStore` the same way, each with the stamp
 *   of its log: an event after its end makes it read again. Releases with other fields or another fold have their own file
 * - Every append rewrites the empty marker `wavesDir()/<id>.changed` (`waveChangedPath`): the notifier watches
 *   `wavesDir()`, while the log lies in the wave's home
 * - `pokeWave` writes the poke marker first: a live runner that holds the lock sees it and looks again before it ends.
 *   A new runner starts from the current release (`currentFactoryRoot`), whichever release this process runs
 * - The runner clears the marker when it looks at the wave: one that ended with the marker still there did not start,
 *   which only `pokeWaveRunner` waits for and reports
 * - A wave's syncs (`WaveSync`, contracts target-sync and sync-notices) lie in `syncs.jsonl` in its home, never as wave
 *   events: an older release's fold throws on an unknown kind. One `appendFile` per sync; a line cut short is skipped
 */
import { appendFile, mkdir, readdir, readFile, realpath, rm, stat, symlink, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { Log, record, type Fold } from "memory-store";
import type { DecisionAsk, Unknown, WaveDeclaration, WaveDependency } from "../answers.ts";
import type { FactoryCard } from "../base/card.ts";
import type { SlotDependencies } from "../pool/pi-slots-folder.ts";
import { currentFactoryRoot, WAVE_RUNNER_ENTRY } from "../base/release-roots.ts";
import { factoryHome, waveLockPath, wavePath, wavesDir } from "../base/home.ts";
import { lockFile, lockHeld, lockRunner, withLock } from "../base/lock.ts";
import { stopProcesses, type RunnerEnv } from "../base/spawn.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { RUNNER_START_WAIT_MS, runnerStartFailure, startLoggedRunner } from "../task/launch.ts";
import { listTasks, tagInGroup, type TaskRecord } from "../task/tasks.ts";
import { byId, errorText, FactoryError, fileStamp, ifMissing, isBusy, oneLine, readJsonl, short, writeAtomic } from "../base/util.ts";
import { isWaveId } from "../wave-graph/upstreams.ts";
import { applyWaveEvent, initialFold, isOpenWave, waveDigest, waveFinal, type FoldedWave, type NewWaveEvent, type WaveDigest, type WaveEvent, type WaveFile, type WaveFold } from "./wave-record.ts";

export { waveLockPath, wavePath, wavesDir };

/** A new wave's home: `<store>/run/waves/<tag>/<id 8>` when its plan's store exists, else `<factory home>/homes/<tag>/<id 8>`. */
export function waveHome(wave: { id: string; tag: string; plan: string | null }): string {
  const store = wave.plan ? join(memoryStoreRoot(), wave.plan) : null;
  const root = store !== null && existsSync(store) ? join(store, "run", "waves") : join(factoryHome(), "homes");
  return join(root, wave.tag, wave.id.slice(0, 8));
}

/** The wave's entry in `wavesDir()`: a link to its home. */
export function waveDir(id: string): string {
  return join(wavesDir(), id);
}

/** Where the detached runner of a wave writes its stdout and stderr. */
export function waveLogPath(id: string): string {
  return join(wavesDir(), `${id}.log`);
}

/** Rewritten empty after every append to the wave's log (`appendWaveEvents`): a watch of `wavesDir()` hears it. */
export function waveChangedPath(id: string): string {
  return join(wavesDir(), `${id}.changed`);
}

/** The poke marker: present while a poke has not been looked at yet. */
export function wavePokePath(id: string): string {
  return join(wavesDir(), `${id}.poke`);
}

/** The reviewer's sessions and patch files of the wave. */
export function waveReviewsDir(id: string): string {
  return join(waveDir(id), "reviews");
}

/** Takes the wave runner's lock for this process: a `busy` FactoryError while a live runner holds it. */
export async function lockWave(id: string): Promise<void> {
  await lockFile(waveLockPath(id), `wave ${id.slice(0, 8)} has a runner`);
}

/**
 * Makes the wave's runner look at the wave: the marker, then a new runner with `env` (default `process.env`) unless a
 * live one holds the wave's lock. Resolves with true when it started a runner.
 */
export async function pokeWave(id: string, env?: RunnerEnv): Promise<boolean> {
  return (await pokeFrom(await currentFactoryRoot(), id, env)) === "started";
}

/** `pokeWave` with a new runner starting from the factory root `root`; `live`: a runner holds the wave already. */
async function pokeFrom(root: string, id: string, env: RunnerEnv = process.env): Promise<"started" | "live"> {
  if (!isWaveId(id)) throw new Error(`${id} is not a wave id`);
  await mkdir(wavesDir(), { recursive: true });
  // The marker first: a runner that holds the lock now looks for it after it let the lock go.
  await writeFile(wavePokePath(id), "", "utf8");
  try {
    await lockWave(id);
  } catch (error) {
    if (isBusy(error)) return "live";
    throw error;
  }
  const entry = join(root, WAVE_RUNNER_ENTRY);
  await startLoggedRunner({ lock: waveLockPath(id), argv: [entry, id], env, log: waveLogPath(id), cwd: dirname(entry) });
  return "started";
}

/** Pokes the wave's runner and waits until a new one looked at the wave; one that cannot start or ends before that is `failed`, naming its release. */
export async function pokeWaveRunner(id: string, env?: RunnerEnv): Promise<void> {
  const root = await currentFactoryRoot();
  const poked = await pokeFrom(root, id, env).catch(async (error: unknown) => {
    throw await runnerStartFailure(`wave ${short(id)}`, root, waveLogPath(id), oneLine(errorText(error)));
  });
  if (poked === "live") return;
  if (!(await runnerLooked(id))) throw await runnerStartFailure(`wave ${short(id)}`, root, waveLogPath(id));
}

/** Whether the wave's new runner cleared the poke marker, or still lives after `RUNNER_START_WAIT_MS`. */
async function runnerLooked(id: string): Promise<boolean> {
  const isPokePending = () => existsSync(wavePokePath(id));
  const deadline = Date.now() + RUNNER_START_WAIT_MS;
  while (isPokePending() && Date.now() < deadline) {
    // The marker again after the lock: the runner may have looked and ended in between.
    if (!(await lockHeld(waveLockPath(id)))) return !isPokePending();
    await Bun.sleep(RUNNER_POLL_MS);
  }
  return true;
}

/** The wave's live runner: the holder of its lock (`lockRunner`), named by the wave id; as a list. */
export async function liveWaveRunners(id: string): Promise<number[]> {
  const pid = isWaveId(id) ? await lockRunner(waveLockPath(id), id) : null;
  return pid === null ? [] : [pid];
}

/** Ends the wave's runners (SIGTERM: the runner cancels its commands and lets the lock go). */
export function stopWaveRunners(id: string): Promise<void> {
  return stopProcesses(() => liveWaveRunners(id), `the runner of wave ${id}`);
}

export async function clearPoke(id: string): Promise<void> {
  await rm(wavePokePath(id), { force: true });
}

const RUNNER_POLL_MS = 20;

/** How long an index update waits for the index lock before the index counts as busy. */
const INDEX_LOCK_WAIT_MS = 10_000;

/** How long a final wave, from its last write, stays in the default listing and in its repository's index. */
export const RECENT_WAVES_MS = 24 * 60 * 60 * 1000;

const LOG_FILE = "wave.jsonl";

const WAVE_RECORD = record("wave", { describe: "A wave's declaration and the events its state folds from", fields: {} });

/** A wave whose log this release cannot fold. */
export class UnreadableWave extends Error {
  readonly unknown: Unknown;
  constructor(id: string, why: string) {
    super(`wave ${id}: ${why}`);
    this.name = "UnreadableWave";
    this.unknown = { kind: "wave", id, why };
  }
}

/** The kept state of a wave: null before its declaration (seq 1). */
type WaveState = { declaration: WaveDeclaration; fold: WaveFold } | null;

const WAVE_FOLD: Fold<WaveState> = {
  // A new version whenever `applyWaveEvent` or `WaveFold` changes: memory-store then replays each wave once.
  version: "19",
  initial: null,
  // Steps in place: memory-store hands each fold a state of its own, parsed from its file or replayed from `initial`.
  step(state, action) {
    if (state === null) {
      // SAFETY: seq 1 of a wave log is the declaration createWave wrote.
      // A wave of an earlier release also declares the `way` its agents run, which says nothing any more.
      const { way: _way, ...declaration } = action.data as unknown as WaveDeclaration & { way?: string };
      return { declaration, fold: initialFold(declaration) };
    }
    try {
      // SAFETY: every later action is a wave event appendWaveEvents wrote.
      applyWaveEvent(state.fold, state.declaration, action.data as unknown as WaveEvent);
    } catch (error) {
      throw new UnreadableWave(state.declaration.id, `this release cannot read its log: ${oneLine(errorText(error))}`);
    }
    return state;
  },
};

/**
 * Which waves `listWaves` reads.
 * - `scope`: `open` the index's open waves, `recent` (default) those and the final ones last written within `RECENT_WAVES_MS`,
 *   `all` every wave linked from `wavesDir()`
 * - `plan`, `ids`: those waves whatever `scope` says; `repo`, `tag` (and `plan`, `ids` when both are given) narrow
 * - `skipIds`: waves not read at all
 */
export type WaveFilter = { repo?: string; plan?: string; ids?: string[]; tag?: string; scope?: "open" | "recent" | "all"; skipIds?: ReadonlySet<string> };

type WaveLog = Log<Record<string, never>, WaveState>;

function logAt(path: string): WaveLog {
  return new Log(WAVE_RECORD, path, {}, { fold: WAVE_FOLD });
}

function waveLog(id: string): WaveLog {
  return logAt(wavePath(id));
}

function indexPath(repo: string): string {
  return join(wavesDir(), "index", `${encodeURIComponent(repo)}.json`);
}

/** A line of the origins file: the session that declared the wave, null for none. */
type WaveOrigin = Pick<WaveDeclaration, "id" | "origin">;

function originsPath(): string {
  return join(wavesDir(), "index", "origins.jsonl");
}

/** A wave's repository, its plan store and the commit its merge produced, null for none; a line of the ended waves' file. */
export type MergeOfWave = Pick<WaveDeclaration, "id" | "repo" | "plan"> & { commit: string | null };

function endedWavesPath(): string {
  return join(wavesDir(), "index", "ended.jsonl");
}

/** Raised when what is kept of an ended wave changes (`waveDigest` in `wave-record.ts`); a new fold version has a file of its own by itself. */
const ENDED_WAVE_VERSION = 1;

/** A line of the plan waves' file, `log` the stamp of the wave's log before it was read. */
type KeptWave = { id: string; log: string | null; wave: WaveDigest };

function planWavesPath(): string {
  return join(wavesDir(), "index", `plan-waves-${WAVE_FOLD.version}.${ENDED_WAVE_VERSION}.jsonl`);
}

/** `state` of a declared wave; a log without its declaration throws. */
function declaredState(state: WaveState | undefined, id: string): NonNullable<WaveState> {
  if (state == null) throw new UnreadableWave(id, "the declaration is missing or corrupt");
  return state;
}

async function keptState(log: WaveLog, id: string): Promise<NonNullable<WaveState> & { seq: number }> {
  const { seq, state } = await log.folded();
  return { seq, ...declaredState(state, id) };
}

/** Makes a new wave's home with its log holding its declaration and its index entry, then links it from `wavesDir()`. Throws when the wave exists. */
export async function createWave(declaration: WaveDeclaration): Promise<void> {
  if (!isWaveId(declaration.id)) throw new Error(`${declaration.id} is not a wave id`);
  const home = waveHome(declaration);
  await mkdir(home, { recursive: true });
  // Exclusive create: an existing wave throws; the link comes last, it makes the wave visible.
  await writeFile(join(home, LOG_FILE), "", { encoding: "utf8", flag: "wx" });
  const log = logAt(join(home, LOG_FILE));
  await log.event({ ...declaration }, "factory");
  await syncIndex(declaration.id, log);
  await mkdir(wavesDir(), { recursive: true });
  await symlink(home, waveDir(declaration.id));
}

/** Appends one event to an existing wave. Returns the event as written. */
export async function appendWaveEvent(id: string, event: NewWaveEvent): Promise<WaveEvent> {
  const [written] = (await appendWaveEvents(id, [event])) ?? [];
  return written;
}

type ChooseWaveEvents = (fold: WaveFold, readEvents: () => Promise<WaveEvent[]>) => NewWaveEvent[] | null | Promise<NewWaveEvent[] | null>;

/**
 * Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold
 * read under that lock (a compare-and-append): it returns the events, or null to append nothing; it may throw. It never
 * appends to the same wave nor reads it with `readWave`, which may take the lock it runs inside and wait for ever:
 * `readEvents` answers the wave's events under that lock. Returns the events as written, null when the function returned
 * null.
 */
export async function appendWaveEvents(id: string, events: NewWaveEvent[] | ChooseWaveEvents): Promise<WaveEvent[] | null> {
  if (!isWaveId(id)) throw new FactoryError("not_found", `${id} is not a wave id`);
  if ((await ifMissing(stat(wavePath(id)), null)) === null) throw new FactoryError("not_found", `no wave ${id}`);
  const log = waveLog(id);
  const appended = await log.appendWith(async (view) => {
    const chosen = typeof events === "function" ? await events(declaredState(view.fold, id).fold, () => loggedEvents(log)) : events;
    if (chosen === null) return null;
    const at = new Date().toISOString();
    return chosen.map((event) => ({ op: "event", data: { ...event, at: event.at ?? at } }));
  }, "factory");
  if (appended === null) return null;
  await writeFile(waveChangedPath(id), "", "utf8");
  await syncIndex(id, log);
  // SAFETY: the actions are the events just built from `chosen`.
  return appended.map((action) => action.data as unknown as WaveEvent);
}

/** A move of the wave's central branch its tasks sync to (contract target-sync). */
export interface WaveSync {
  at: string;
  /** The central branch's tip the record is about (moved by a merge of its source or of a task): tasks of the wave merge exactly this commit. */
  commit: string;
  /** The orchestrator's message (syncMessage plus the affected task keys with their files and predicted conflicts); null: no task affected, silent. */
  message: string | null;
  /** Merging the branch is predicted to conflict in a started task; absent on a record of an older release: read as true. */
  hasConflict?: boolean;
}

const syncsPath = (waveId: string): string => join(waveDir(waveId), "syncs.jsonl");

export async function appendWaveSync(waveId: string, sync: WaveSync): Promise<void> {
  await appendFile(syncsPath(waveId), `${JSON.stringify(sync)}\n`);
}

/** Oldest first; [] when none. */
export async function readWaveSyncs(waveId: string): Promise<WaveSync[]> {
  return readJsonl<WaveSync>(syncsPath(waveId));
}

/** The wave's file. A missing wave is a `not_found` `FactoryError`; one whose log cannot be folded an `UnreadableWave`. */
export async function readWave(id: string): Promise<WaveFile> {
  const log = await linkedLog(id);
  return waveFileOf(await keptState(log, id), log);
}

/** The log of an existing wave; `not_found` for a missing one or a dangling link. */
async function linkedLog(id: string): Promise<WaveLog> {
  if (!isWaveId(id)) throw new FactoryError("not_found", `${id} is not a wave id`);
  if ((await ifMissing(stat(wavePath(id)), null)) === null) throw new FactoryError("not_found", `no wave ${id}`);
  return waveLog(id);
}

/**
 * The waves `filter` chooses (`WaveFilter`), oldest first; waves declared in the same millisecond by id (stable, not
 * their declaration order), never in the varying order the directories are read in. A wave whose link dangles is left out;
 * one that cannot be read throws `UnreadableWave`: a caller that decides what is free or gone never misses it.
 */
export async function listWaves(filter: WaveFilter = {}): Promise<WaveFile[]> {
  return everyWave(await readChosenWaves(filter));
}

/** The waves `listWaves({ plan: store })` answers for each of `stores`, without their events and ended ones as kept, by store, from one listing of the wave links. */
export async function listWavesByStore(stores: ReadonlySet<string>): Promise<Map<string, WaveDigest[]>> {
  const linkedIds = await linkedWaveIds();
  const idsByStore = await Promise.all([...stores].map(async (store) => [store, await planWaveIds(store, linkedIds)] as const));
  const ids = idsByStore.flatMap(([, storeIds]) => storeIds);
  // Before the read: an event appended during it makes the kept wave outdated.
  const logs = new Map(ids.map((id) => [id, fileStamp(wavePath(id))]));
  const keptOf = (wave: FoldedWave): KeptWave => ({ id: wave.fold.id, log: logs.get(wave.fold.id) ?? null, wave: isOpenWave(wave) ? wave : waveDigest(wave) });
  const isCurrent = ({ id, log }: KeptWave): boolean => log !== null && log === logs.get(id);
  const { facts, unreadable } = await keptFacts(planWavesPath(), ids, keptOf, (fold) => waveFinal(fold.stage), isCurrent);
  if (unreadable.length > 0) throw unreadable[0];
  const wavesOf = (store: string, storeIds: readonly string[]): WaveDigest[] =>
    storeIds.flatMap((id) => facts.get(id)?.wave ?? []).filter((wave) => wave.fold.plan === store).sort(declarationOrder);
  return new Map(idsByStore.map(([store, storeIds]) => [store, wavesOf(store, storeIds)]));
}

const declarationOrder = (a: WaveDigest, b: WaveDigest): number =>
  a.declaration.createdAt.localeCompare(b.declaration.createdAt) || a.declaration.id.localeCompare(b.declaration.id);

/**
 * `listWaves` for views: the waves that can be read, and the others by name.
 * - `unreadable` may name waves outside `filter`'s repo, tag or plan: what they are is not known
 * - Never decide from it that something is free or gone
 */
export async function listReadableWaves(filter: WaveFilter = {}): Promise<{ waves: WaveFile[]; unreadable: Unknown[] }> {
  const { waves, unreadable } = await readChosenWaves(filter);
  return { waves, unreadable: unreadable.map((error) => error.unknown) };
}

type ReadWaves = { waves: WaveFile[]; unreadable: UnreadableWave[] };

/** The waves of a read in which none was unreadable; else throws. */
function everyWave({ waves, unreadable }: ReadWaves): WaveFile[] {
  if (unreadable.length > 0) throw unreadable[0];
  return waves;
}

/** The waves `filter` chooses, oldest first. */
async function readChosenWaves(filter: WaveFilter): Promise<ReadWaves> {
  const ids = (await chosenWaveIds(filter)).filter((id) => !filter.skipIds?.has(id));
  const { read, unreadable } = await readLinked(ids, readWave);
  const isWanted = ({ declaration }: FoldedWave): boolean =>
    (filter.repo === undefined || declaration.repo === filter.repo) &&
    (filter.tag === undefined || tagInGroup(declaration.tag, filter.tag)) &&
    (filter.plan === undefined || declaration.plan === filter.plan) &&
    (filter.ids === undefined || filter.ids.includes(declaration.id));
  return { waves: read.filter(isWanted).sort(declarationOrder), unreadable };
}

async function chosenWaveIds(filter: WaveFilter): Promise<readonly string[]> {
  if (filter.ids !== undefined) return filter.ids;
  if (filter.plan !== undefined) return planWaveIds(filter.plan, await linkedWaveIds());
  const scope = filter.scope ?? "recent";
  return scope === "all" ? linkedWaveIds() : indexedWaveIds(filter.repo, scope);
}

/** The id of every wave linked from `wavesDir()`, a dangling link's too. */
async function linkedWaveIds(): Promise<string[]> {
  return (await ifMissing(readdir(wavesDir()), [])).filter(isWaveId);
}

/** Reads each wave of `ids` with `readOne`: a missing one is left out, one whose log cannot be folded is in `unreadable`. */
async function readLinked<T>(ids: readonly string[], readOne: (id: string) => Promise<T>): Promise<{ read: T[]; unreadable: UnreadableWave[] }> {
  const read: T[] = [];
  const unreadable: UnreadableWave[] = [];
  const readInto = async (id: string): Promise<void> => {
    try {
      read.push(await readOne(id));
    } catch (error) {
      const isMissing = error instanceof FactoryError && error.code === "not_found";
      if (error instanceof UnreadableWave) unreadable.push(error);
      else if (!isMissing) throw error;
    }
  };
  await Promise.all(ids.map(readInto));
  return { read, unreadable };
}

/** The plan name of a store `<repo dir>/<plan name>`. */
export function planNameOf(store: string): string {
  return store.slice(store.indexOf("/") + 1);
}

/** The `.deps` links of a wave's pi-slots: its declaration's dependencies as shared checkouts of its plan; undefined without a plan. */
export function waveSlotDependencies(wave: Pick<WaveDeclaration, "plan" | "dependencies">): SlotDependencies | undefined {
  if (wave.plan === null) return undefined;
  return { plan: planNameOf(wave.plan), dependencies: wave.dependencies ?? [] };
}

/** The plan store's dependencies: those of its most recently declared wave that has any; [] when none has. */
export async function storeDependencies(store: string): Promise<WaveDependency[]> {
  const waves = await listWaves({ plan: store });
  const latest = waves.findLast(({ declaration }) => (declaration.dependencies ?? []).length > 0);
  return latest?.declaration.dependencies ?? [];
}

/** The ids among `linkedIds` (`linkedWaveIds`) of the waves whose home lies in the plan store `store`: the links that lead to these homes. */
async function planWaveIds(store: string, linkedIds: readonly string[]): Promise<string[]> {
  const homes = await waveHomesUnder(join(memoryStoreRoot(), store, "run", "waves"));
  const realHomes = new Set(await Promise.all(homes.map((home) => ifMissing(realpath(home), null))));
  // A home is named by the first 8 characters of its wave's id: only these links need resolving.
  const homeNames = new Set(homes.map((home) => basename(home)));
  const candidates = linkedIds.filter((id) => homeNames.has(id.slice(0, 8)));
  const linkedHomes = await Promise.all(candidates.map((id) => ifMissing(realpath(waveDir(id)), null)));
  return candidates.filter((_id, index) => linkedHomes[index] !== null && realHomes.has(linkedHomes[index]!));
}

/** The wave homes in `dir` and below: the directories holding a wave log (nested by the waves' tags). */
async function waveHomesUnder(dir: string): Promise<string[]> {
  const entries = await ifMissing(readdir(dir, { withFileTypes: true }), []);
  if (entries.some((entry) => entry.name === LOG_FILE)) return [dir];
  const subdirs = entries.filter((entry) => entry.isDirectory()).map((entry) => join(dir, entry.name));
  return (await Promise.all(subdirs.map(waveHomesUnder))).flat();
}

/**
 * The folds of the linked waves the session `origin` declared. For views, as `listReadableWaves`: `unreadable` names its
 * waves that cannot be read, and those of unknown origin.
 */
export async function sessionWaveFolds(origin: string): Promise<{ folds: WaveFold[]; unreadable: Unknown[] }> {
  const linkedIds = await linkedWaveIds();
  const originOf = ({ fold }: FoldedWave): WaveOrigin => ({ id: fold.id, origin: fold.origin });
  const { facts: origins, unreadable: unknownOrigin } = await keptFacts(originsPath(), linkedIds, originOf, () => true);
  const ownIds = linkedIds.filter((id) => origins.get(id)?.origin === origin);
  const { read: folds, unreadable } = await readLinked(ownIds, readFold);
  return { folds, unreadable: [...unknownOrigin, ...unreadable].map((error) => error.unknown) };
}

/**
 * The merges of `repo`'s linked waves, however old; reads only the waves not known as ended. One that cannot be read is
 * left out: a caller must take a commit missing here as not merged.
 */
export async function waveMerges(repo: string): Promise<MergeOfWave[]> {
  const linkedIds = await linkedWaveIds();
  const mergeOf = ({ fold }: FoldedWave): MergeOfWave => ({ id: fold.id, repo: fold.repo, plan: fold.plan, commit: fold.merge?.to ?? null });
  const { facts: merges } = await keptFacts(endedWavesPath(), linkedIds, mergeOf, (fold) => waveFinal(fold.stage));
  return linkedIds.flatMap((id) => merges.get(id) ?? []).filter((merge) => merge.repo === repo);
}

/**
 * One fact of each wave in `ids` by wave id, those of removed waves among them. Reads only the waves the file `path`
 * lacks or holds outdated (not `isCurrent`), and adds to it the facts of those whose fact lasts (`isLasting`).
 */
async function keptFacts<Fact extends { id: string }>(
  path: string,
  ids: readonly string[],
  factOf: (wave: FoldedWave) => Fact,
  isLasting: (fold: WaveFold) => boolean,
  isCurrent: (fact: Fact) => boolean = () => true,
): Promise<{ facts: Map<string, Fact>; unreadable: UnreadableWave[] }> {
  const facts = new Map((await readJsonl<Fact>(path)).filter(isCurrent).map((fact) => [fact.id, fact]));
  const missingIds = ids.filter((id) => !facts.has(id));
  const { read, unreadable } = await readLinked(missingIds, readFoldedWave);
  for (const wave of read) facts.set(wave.fold.id, factOf(wave));
  const lasting = read.filter(({ fold }) => isLasting(fold)).map(factOf);
  if (lasting.length > 0) {
    await mkdir(dirname(path), { recursive: true });
    await appendFile(path, lasting.map((fact) => `${JSON.stringify(fact)}\n`).join(""));
  }
  return { facts, unreadable };
}

async function readFoldedWave(id: string): Promise<FoldedWave> {
  const { declaration, fold } = await keptState(await linkedLog(id), id);
  return { declaration, fold };
}

async function readFold(id: string): Promise<WaveFold> {
  return (await readFoldedWave(id)).fold;
}

/** The ids of the open waves (and with `recent` the final ones last written within the window) of `repo`, of every repository without one. */
async function indexedWaveIds(repo: string | undefined, scope: "open" | "recent"): Promise<string[]> {
  const indexFiles = repo !== undefined ? [indexPath(repo)] : (await ifMissing(readdir(join(wavesDir(), "index")), [])).filter((name) => name.endsWith(".json")).map((name) => join(wavesDir(), "index", name));
  const ids: string[] = [];
  const now = Date.now();
  for (const path of indexFiles) {
    for (const [id, endedAt] of Object.entries(await readIndex(path))) {
      const isChosen = scope === "open" ? endedAt === null : !isWrittenBeforeWindow(endedAt, now);
      if (isChosen) ids.push(id);
    }
  }
  return ids;
}

function isWrittenBeforeWindow(lastWriteAt: string | null, now: number): boolean {
  return lastWriteAt !== null && Date.parse(lastWriteAt) < now - RECENT_WAVES_MS;
}

async function readIndex(path: string): Promise<Record<string, string | null>> {
  const text = await ifMissing(readFile(path, "utf8"), "{}");
  try {
    return JSON.parse(text) as Record<string, string | null>;
  } catch (error) {
    throw new Error(`the wave index ${path} is corrupt: ${errorText(error)}`);
  }
}

/**
 * Changes a repository's index under its own lock, dropping the entries last written before the window. Never taken under a
 * wave log's lock.
 */
async function updateIndex(path: string, change: (entries: Record<string, string | null>) => void | Promise<void>): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  await withLock(`${path}.lock`, `the wave index ${path} is busy, try again`, INDEX_LOCK_WAIT_MS, async () => {
    const entries = await readIndex(path);
    await change(entries);
    const now = Date.now();
    const kept = Object.entries(entries).filter(([, endedAt]) => !isWrittenBeforeWindow(endedAt, now));
    await writeAtomic(path, JSON.stringify(Object.fromEntries(kept)));
  });
}

/** The wave's index entry from its newest fold: null while open, else the time of its latest event. */
async function indexEntryOf(id: string, log: WaveLog): Promise<string | null> {
  const { seq, fold } = await keptState(log, id);
  if (!waveFinal(fold.stage)) return null;
  const [latest] = await log.since(seq - 1);
  // SAFETY: a final wave's latest action is a wave event appendWaveEvents wrote.
  return (latest.data as unknown as WaveEvent).at;
}

/** Sets the wave's index entry when the index disagrees: a final wave counts from its last write, so a write after its end brings it back. */
async function syncIndex(id: string, log: WaveLog): Promise<void> {
  const { fold } = await keptState(log, id);
  const entry = await indexEntryOf(id, log);
  if ((await readIndex(indexPath(fold.repo)))[id] === entry) return;
  await updateIndex(indexPath(fold.repo), async (entries) => {
    // Read again under the index's lock: of two appends racing here, the later one writes the newest fold's entry.
    entries[id] = await indexEntryOf(id, log);
  });
}

/** The wave's file from its kept fold: the log's events up to the fold's seq, the declaration (seq 1) left out. */
async function waveFileOf(state: NonNullable<WaveState> & { seq: number }, log: WaveLog): Promise<WaveFile> {
  return { declaration: state.declaration, fold: state.fold, events: await loggedEvents(log, state.seq) };
}

/** The wave's events up to `lastSeq`, read without the log's lock. */
async function loggedEvents(log: WaveLog, lastSeq = Infinity): Promise<WaveEvent[]> {
  const actions = await log.since(1);
  // SAFETY: every action after seq 1 is a wave event appendWaveEvents wrote.
  return actions.filter((action) => action.seq <= lastSeq).map((action) => action.data as unknown as WaveEvent);
}

/** Removes the wave's link, its index entry, its runner log, its lock, its change and poke markers. Its home, tasks and central branch stay. */
export async function removeWave(id: string): Promise<void> {
  if (!isWaveId(id)) return;
  // Every index: a wave whose home is gone no longer tells its repository.
  for (const name of await ifMissing(readdir(join(wavesDir(), "index")), [])) {
    if (!name.endsWith(".json")) continue;
    const path = join(wavesDir(), "index", name);
    if (id in (await readIndex(path))) await updateIndex(path, (entries) => {
      delete entries[id];
    });
  }
  for (const path of [waveDir(id), waveLogPath(id), waveLockPath(id), waveChangedPath(id), wavePokePath(id)]) await rm(path, { recursive: true, force: true });
}

/**
 * The wave `name` names: its id or a unique prefix of it, else its tag (the newest wave carrying it that is not
 * cancelled, as `after` resolves one). An id prefix wins over a tag: only a name no id starts with reads every wave.
 */
export async function findWave(name: string): Promise<WaveFile> {
  const linkedIds = await linkedWaveIds();
  const wanted = name.trim();
  const isIdPrefix = wanted === "" || linkedIds.some((id) => id.startsWith(wanted));
  if (isIdPrefix) return readWave(byId(linkedIds, (id) => id, wanted, "wave"));
  const tagged = await listWaves({ scope: "all", tag: wanted });
  const newest = tagged.filter(({ declaration, fold }) => declaration.tag === wanted && fold.stage !== "cancelled").at(-1);
  if (newest === undefined) throw new FactoryError("not_found", `no wave has an id starting with "${wanted}" or the tag ${wanted} without being cancelled`);
  return newest;
}

/** The records of the wave's tasks (those it started and that were not removed). */
export async function waveRecords(id: string): Promise<TaskRecord[]> {
  return (await listTasks()).filter((record) => record.wave === id);
}

/** A word to the supervisor, the reviewer's `notify_supervisor` when `by` is absent: one `note` event, which `notify.ts` turns into one notice to the wave's origin. */
export async function noteToSupervisor(waveId: string, text: string, taskId: string | null, by?: "orchestrator" | "plan" | "plan_failed" | "retry" | "stranded", card?: FactoryCard, ask?: DecisionAsk): Promise<void> {
  await appendWaveEvents(waveId, [{ kind: "note", text, taskId, ...(by === undefined ? {} : { by }), ...(card === undefined ? {} : { card }), ...(ask === undefined ? {} : { ask }) }]);
}
