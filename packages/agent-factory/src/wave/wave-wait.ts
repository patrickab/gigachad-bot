/**
 * `tasks.wait`, the supervisor's completion signal: `waitForTasks` reads the watched tasks, waves and gate proofs until
 * all rest or one needs attention, or the timeout passes.
 * - It reads once at its start, then only after a file of its subjects changed (`hearChanges`), after `FALLBACK_MS` for
 *   what changes no file (a killed runner) and at its deadline
 * - The folders are watched before the first read and what they tell during a read counts after it, so no change is lost.
 *   A runner writes its last state before it releases its lock: both are heard, and the later one ends the wait
 * - Only the files named in a `WatchedFolder` count: a read may write others, which must not start the next one.
 *   Messages and an agent's work (`thread-activity/`) are not heard
 * - A watch (`Watched`) is read anew each time: new tasks and waves of a tag count as they appear
 * - A queued wave that can still start neither rests nor needs attention: it starts once the waves it waits for merge
 * - Ids given are resolved once (`watchedIds`), so a prefix that turns ambiguous later does not end the wait
 * - A watched workspace rests when it is neither landing nor reviewing; the caller hands in the reader of its view and
 *   the folder of its record, as this tier may not import the workspace area
 */
import { mkdirSync, watch, type FSWatcher } from "node:fs";
import { readdir } from "node:fs/promises";
import type { WaveView, WorkspaceView } from "../answers.ts";
import { needsAttention, rests, tasksIn } from "../task/task-views.ts";
import type { TaskView } from "../answers.ts";
import { tagInGroup, tasksDir, tasksWithIds, type TaskRecord } from "../task/tasks.ts";
import { errorText, FactoryError, ifMissing } from "../base/util.ts";
import { findProof, proofNeedsAttention, proofRests, proofsDir, proofView, type ProofView } from "../central-worktree/central.ts";
import type { WaveFile } from "./wave-record.ts";
import { listWaves, readWave, wavesDir } from "./wave-store.ts";
import { findTask } from "./wave-task-steps.ts";
import { lookWave, taskView, waveLookRests, waveNeedsAttention } from "./wave-views.ts";

/** How long a wait hears nothing before it reads all the same. */
const FALLBACK_MS = 30_000;
/** From a heard change to its read: a burst is read once, and a runner that takes its lock again at once has it by then. */
const SETTLE_MS = 200;

/** A file named by the id of a task, wave, proof or workspace (`crypto.randomUUID()`), and what follows it. */
const SUBJECT_FILE = /^([0-9a-f-]{36})(.*)$/;

/** A folder whose files `<id><suffix>` tell of the subject `id`: its record appears as `recordSuffix`, its changes as `changeSuffixes`. */
type WatchedFolder = { dir: string; recordSuffix: string; changeSuffixes: readonly string[] };

const taskFolder = (): WatchedFolder => ({ dir: tasksDir(), recordSuffix: ".json", changeSuffixes: [".changed", ".lock"] });
/** A wave appears as the link `<id>` to its home. */
const waveFolder = (): WatchedFolder => ({ dir: wavesDir(), recordSuffix: "", changeSuffixes: [".changed", ".lock"] });
const proofFolder = (): WatchedFolder => ({ dir: proofsDir(), recordSuffix: ".jsonl", changeSuffixes: [".runner.lock"] });
const workspaceFolder = (dir: string): WatchedFolder => ({ dir, recordSuffix: ".json", changeSuffixes: [] });

type WatchedRecords = { records: TaskRecord[]; waves: WaveFile[]; proofs?: string[] };

/** What a `tasks.wait` watches: its current records, and the folders that tell when to read them again. */
type Watched = {
  folders: WatchedFolder[];
  /** Tasks and waves that appear during the wait may belong to it. */
  takesNewIds: boolean;
  read: () => Promise<WatchedRecords>;
};

/** The workspaces (exact ids) a `tasks.wait` watches, the reader of their current view and the folder of their records `<id>.json`. */
export type WatchedWorkspaces = { ids: string[]; read: (id: string) => Promise<WorkspaceView>; dir: string };

/** `proofs` and `workspaces` only when the wait watches them: the answer of every other wait is as before. */
export type WaitAnswer = { tasks: TaskView[]; waves: WaveView[]; proofs?: ProofView[]; workspaces?: WorkspaceView[]; attention: string[]; timedOut: boolean };

/** What a wait of workspaces alone watches. */
export const watchedNothing: Watched = { folders: [], takesNewIds: false, read: async () => ({ records: [], waves: [] }) };

export const isWorkspaceRunning = (view: WorkspaceView): boolean => view.state === "landing" || view.state === "reviewing";

/**
 * Waits until all watched tasks and waves rest, one needs attention, the deadline passes or nothing is watched.
 * `fallbackMs`: only tests set it.
 */
export async function waitForTasks(watched: Watched, timeoutMs: number, signal: AbortSignal | undefined, workspaces?: WatchedWorkspaces, fallbackMs = FALLBACK_MS): Promise<WaitAnswer> {
  const deadline = Date.now() + timeoutMs;
  const remainingMs = () => Math.max(0, deadline - Date.now());
  const folders = [...watched.folders, ...(workspaces === undefined ? [] : [workspaceFolder(workspaces.dir)])];
  const passedOverIds = new Set<string>();
  const changes = hearChanges(folders);
  try {
    while (true) {
      const isLastRead = remainingMs() === 0;
      changes.forget();
      // Listed before the read: what exists by now and is not among the read's subjects is not the wait's.
      const listedIds = watched.takesNewIds ? await recordedIds(folders) : [];
      const { answer, subjectIds, hasEnded } = await orAborted(() => readWatched(watched, workspaces), signal);
      if (hasEnded || isLastRead) return { ...answer, timedOut: !hasEnded };
      for (const id of listedIds) if (!subjectIds.has(id)) passedOverIds.add(id);
      const isSubject = (id: string) => subjectIds.has(id) || (watched.takesNewIds && !passedOverIds.has(id));
      await orAborted(() => changes.heard(isSubject, Math.min(fallbackMs, remainingMs())), signal);
      await orAborted(() => Bun.sleep(Math.min(SETTLE_MS, remainingMs())), signal);
    }
  } finally {
    changes.close();
  }
}

/** What `work` resolves with; an abort of `signal` rejects at once and leaves `work` to end on its own. */
async function orAborted<T>(work: () => Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  if (signal === undefined) return work();
  const { promise: aborted, reject } = Promise.withResolvers<never>();
  const onAbort = () => reject(new FactoryError("failed", "tasks.wait was aborted"));
  if (signal.aborted) onAbort();
  signal.addEventListener("abort", onAbort);
  try {
    return await Promise.race([aborted, work()]);
  } finally {
    signal.removeEventListener("abort", onAbort);
  }
}

/** The ids of every subject recorded in `folders`, watched or not. */
async function recordedIds(folders: readonly WatchedFolder[]): Promise<string[]> {
  const idsIn = async ({ dir, recordSuffix }: WatchedFolder): Promise<string[]> => {
    const names = await ifMissing(readdir(dir), []);
    return names.flatMap((name) => idWithSuffix(name, [recordSuffix]) ?? []);
  };
  return (await Promise.all(folders.map(idsIn))).flat();
}

/** The id of the file `<id><suffix>` when its suffix is one of `suffixes`; undefined for any other file, also a folder like `index`. */
function idWithSuffix(name: string, suffixes: readonly string[]): string | undefined {
  const [, id, suffix = ""] = SUBJECT_FILE.exec(name) ?? [];
  return suffixes.includes(suffix) ? id : undefined;
}

/**
 * Hears from now until `close` which subjects' files change in `folders`. A folder that cannot be watched is only logged:
 * the wait's fallback reads what it would have told.
 */
function hearChanges(folders: readonly WatchedFolder[]) {
  const heardIds = new Set<string>();
  let onHeard: (id: string) => void = () => undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const watchFolder = ({ dir, recordSuffix, changeSuffixes }: WatchedFolder): FSWatcher[] => {
    const suffixes = [recordSuffix, ...changeSuffixes];
    const logFailure = (error: unknown) => console.error(`factory: tasks.wait watches ${dir}: ${errorText(error)}`);
    try {
      mkdirSync(dir, { recursive: true });
      const watcher = watch(dir, (_event, name) => {
        const id = name === null ? undefined : idWithSuffix(name, suffixes);
        if (id === undefined) return;
        heardIds.add(id);
        onHeard(id);
      });
      return [watcher.on("error", logFailure)];
    } catch (error) {
      logFailure(error);
      return [];
    }
  };
  const watchers = folders.flatMap(watchFolder);

  return {
    /** Resolves once a subject `isSubject` takes was heard since the last `forget`, after `waitMs` at the latest. */
    heard: (isSubject: (id: string) => boolean, waitMs: number): Promise<void> =>
      new Promise((resolve) => {
        if ([...heardIds].some(isSubject)) return resolve();
        timer = setTimeout(resolve, waitMs);
        onHeard = (id) => {
          if (!isSubject(id)) return;
          clearTimeout(timer);
          resolve();
        };
      }),
    forget: () => heardIds.clear(),
    close: () => {
      clearTimeout(timer);
      for (const watcher of watchers) watcher.close();
    },
  };
}

/**
 * One read of all that is watched: the wait's answer, whether it ends the wait, and the ids whose changes matter.
 * A cancelled task of a watched wave needs no attention: it left the wave, which goes on without it.
 */
async function readWatched(watched: Watched, workspaces: WatchedWorkspaces | undefined): Promise<{ answer: Omit<WaitAnswer, "timedOut">; subjectIds: Set<string>; hasEnded: boolean }> {
  const { records, waves: files, proofs: proofIds = [] } = await watched.read();
  const waveIds = new Set(files.map((file) => file.declaration.id));
  // A watched wave's task counts once its wave names it: its record exists before, and a fast coder may rest there
  // while the wave's view still shows the task pending, without its id.
  const named = new Set(files.flatMap((file) => file.fold.tasks.filter((task) => task.started).map((task) => task.id)));
  const recorded = records.filter((record) => record.wave === null || !waveIds.has(record.wave) || named.has(record.id));
  // One read of the open waves for the looks of all watched waves.
  const openWaves = files.length === 0 ? [] : await listWaves({ scope: "open" });
  const [tasks, looks, proofs, workspaceViews] = await Promise.all([
    Promise.all(recorded.map((record) => taskView(record))),
    Promise.all(files.map((file) => lookWave(file.declaration.id, openWaves))),
    Promise.all(proofIds.map(proofView)),
    workspaces === undefined ? [] : Promise.all(workspaces.ids.map((id) => workspaces.read(id))),
  ]);
  // A watched wave answers for its cancelled task: it left the wave.
  const isWavesToAnswer = (view: TaskView) => view.wave !== null && waveIds.has(view.wave) && view.state === "cancelled";
  const attention = [
    ...tasks.filter((view) => needsAttention(view) && !isWavesToAnswer(view)).map((view) => view.id),
    ...looks.filter(waveNeedsAttention).map((look) => look.view.id),
    ...proofs.filter(proofNeedsAttention).map((proof) => proof.id),
  ];
  const doAllRest = tasks.every(rests) && looks.every(waveLookRests) && proofs.every(proofRests) && !workspaceViews.some(isWorkspaceRunning);
  return {
    answer: { tasks, waves: looks.map((look) => look.view), ...(proofs.length === 0 ? {} : { proofs }), ...(workspaces === undefined ? {} : { workspaces: workspaceViews }), attention },
    subjectIds: new Set([...records.map((record) => record.id), ...waveIds, ...named, ...proofIds, ...(workspaces?.ids ?? [])]),
    hasEnded: doAllRest || attention.length > 0,
  };
}

/** The tasks and gate proofs `ids` name (an id no task has may be a proof's). */
export async function watchedIds(ids: readonly string[]): Promise<Watched> {
  const records: TaskRecord[] = [];
  const proofs: string[] = [];
  for (const id of ids) {
    const record = await findTask(id).catch(async (error: unknown) => {
      if (!(error instanceof FactoryError && error.code === "not_found")) throw error;
      proofs.push(await findProof(id).catch(() => Promise.reject(error)));
      return undefined;
    });
    if (record !== undefined) records.push(record);
  }
  return { folders: [taskFolder(), proofFolder()], takesNewIds: false, read: async () => ({ records, waves: [], proofs }) };
}

/** The wave `waveId` and its started tasks. */
export function watchedWave(waveId: string): Watched {
  const read = async () => {
    const wave = await readWave(waveId);
    const startedIds = wave.fold.tasks.filter((task) => task.started).map((task) => task.id);
    const records = await tasksWithIds(startedIds);
    return { records: [...records.values()], waves: [wave] };
  };
  return { folders: [taskFolder(), waveFolder()], takesNewIds: false, read };
}

/** The tasks and waves under `tag`. */
export function watchedTag(tag: string): Watched {
  // A wave's tag never changes: one of another tag is read once per wait.
  const otherTagIds = new Set<string>();
  const read = async () => {
    const records = await tasksIn(undefined, tag);
    const waves: WaveFile[] = [];
    for (const wave of await listWaves({ skipIds: otherTagIds })) {
      if (tagInGroup(wave.declaration.tag, tag)) waves.push(wave);
      else otherTagIds.add(wave.declaration.id);
    }
    return { records, waves };
  };
  return { folders: [taskFolder(), waveFolder()], takesNewIds: true, read };
}
