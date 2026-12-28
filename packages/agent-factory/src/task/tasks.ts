/**
 * The factory's own list of tasks, kept outside any Pi session: one JSON file per task, `<factoryHome>/tasks/<id>.json`.
 * - The task lock `<id>.lock` (`lock.ts`): whoever checks a task's state and then acts on it holds it, and a spawned
 *   runner holds it until it exits
 * - The mark `<id>.pi` (`lockTaskInPi`): a user's Pi writes it before it takes the lock to work the task itself, so nobody
 *   takes it for a runner. It counts only while the process it names holds the lock (`isHeldByPi`)
 * - The mark `<id>.launch` (`lockTaskForLaunch`): the process that launches the task, whose record exists before its runner
 *   does. It counts as the Pi's does (`isBeingLaunched`), so a launch whose process died is none
 * - The marker `<id>.changed` (`signalTaskChanged`, contract task-records): whoever records news in a task's log rewrites
 *   it after the entry, so a watch of `tasksDir()` hears of it without watching session files
 * - The marker `<id>.cancel` (`requestCancel`): the task is to be cancelled and is not yet. It outlives the caller that
 *   asked: whoever completes the cancel removes it (`wave/wave-task-steps.ts`), and so does `tasks.retry`
 * - A task's start command lies in `<id>.start` (`writeTaskStart`, before the record), so listings never parse it; an
 *   older record still holds it inline. `taskStart` reads both, `scripts/migrate-task-starts.ts` moves the old ones
 * - The task index `index/records.jsonl` (contract task-records) keeps what never changes in a record, so a reader chooses
 *   its records before it reads any. It is only a cache, filled by `indexedTasks` without a lock: a task twice in it does
 *   no harm, one missing from it is read again, and only tasks still stored are taken from it. A line without a `tag`
 *   (an older release writes such lines) counts as missing, so the last line with one holds
 */
import type { TaskRole } from "../answers.ts";
import { existsSync, writeFileSync } from "node:fs";
import { appendFile, mkdir, readdir, readFile, rm } from "node:fs/promises";
import { userInfo } from "node:os";
import { dirname, join } from "node:path";
import { lockFile, lockHeld, lockHolderPid, procStart } from "../base/lock.ts";
import { factoryHome } from "../base/home.ts";
import { byId, errorText, FactoryError, ifMissing, nonEmpty, readJsonl, writeAtomic } from "../base/util.ts";

export interface TaskRecord {
  id: string;
  /** The primary checkout's absolute path. */
  repo: string;
  /** The task's own branch, checked out in the pi-slot of the task's current run. */
  branch: string;
  title: string;
  /** Pi's `--session-id`: the session file in `sessionDir` has it in its name. */
  sessionId: string;
  sessionDir: string;
  /** ISO timestamp. */
  createdAt: string;
  /** Who or what the task belongs to: segments joined by `/` (`isTaskTag`), a group is a prefix of them. */
  tag: string;
  /** A memory_store path the task works from; the factory only stores it. */
  plan: string | null;
  /** The wave the task belongs to (`waves.start`, `waves.add`), null for a task outside one. */
  wave: string | null;
  /** The Pi session that started the task (a wave's task: the wave's), notified when it needs attention; null otherwise. */
  origin: string | null;
  /** The start command of a task an older release launched; a new record has none. Read it through `taskStart`. */
  start?: string;
  /** Which system prompt the task's agent starts with, on every runner start; absent: coder. */
  role?: TaskRole;
  /** Ids of the brainstorm ideas or decisions the task comes from (`tasks.start` `from`). */
  from?: string[];
  /**
   * A wave's task with contracts (`contracts.ts`): each contract's stamp (its hash and its facts' hashes) as the task
   * last saw it. Absent: no contracts.
   */
  contracts?: Record<string, ContractStamp>;
  /** Contract follow-ups `contracts.apply` left for the task's next coder turn (it was not running). */
  contractNotes?: string[];
}

/** A contract as a task saw it: the hash of the whole and of each fact (by its path in the store). */
export type ContractStamp = { hash: string; facts: Record<string, string> };

/** A line of the task index: the fields of a record that never change after its first write. */
export type IndexedTask = Pick<TaskRecord, "id" | "origin" | "wave" | "repo" | "tag">;

/** The shape of `crypto.randomUUID()`: a task id never holds a path separator. */
const TASK_ID = /^[0-9a-f-]{36}$/;
const TAG = /^[A-Za-z0-9._@+-]+(\/[A-Za-z0-9._@+-]+)*$/;

export function isTaskTag(tag: string): boolean {
  return TAG.test(tag);
}

/** Whether `tag` is `group` or lies under it: `a` holds `a/b`, not `ab`. */
export function tagInGroup(tag: string, group: string): boolean {
  return tag === group || tag.startsWith(`${group}/`);
}

/** The tag of a task started without one: the system user's name. */
export function systemUser(): string {
  try {
    return userInfo().username;
  } catch {
    // No passwd entry (a container with an arbitrary uid): the login the environment names.
    return process.env.USER ?? process.env.LOGNAME ?? "user";
  }
}

export function tasksDir(): string {
  return join(factoryHome(), "tasks");
}

function taskPath(id: string): string {
  return join(tasksDir(), `${id}.json`);
}

function taskIndexPath(): string {
  return join(tasksDir(), "index", "records.jsonl");
}

function taskStartPath(id: string): string {
  return join(tasksDir(), `${id}.start`);
}

/** Where the detached runner of a task writes its stdout and stderr. */
export function taskLogPath(id: string): string {
  return join(tasksDir(), `${id}.log`);
}

export function taskLockPath(id: string): string {
  return join(tasksDir(), `${id}.lock`);
}

/** Names the Pi session's process that works the task itself (`lockTaskInPi`): `<pid> <start time>`. */
function taskPiPath(id: string): string {
  return join(tasksDir(), `${id}.pi`);
}

/** Names the process that launches the task (`lockTaskForLaunch`): `<pid> <start time>`. */
function taskLaunchPath(id: string): string {
  return join(tasksDir(), `${id}.launch`);
}

/** Rewritten empty after every entry of the task's log that tells its news (`signalTaskChanged`). */
export function taskChangedPath(id: string): string {
  return join(tasksDir(), `${id}.changed`);
}

/**
 * Tells watchers of `tasksDir()` to read the task again; call it once the news can be read in the task's log.
 * Never throws: the entry is recorded, a failed signal is only logged.
 */
export function signalTaskChanged(id: string): void {
  try {
    writeFileSync(taskChangedPath(id), "");
  } catch (error) {
    console.error(`factory: signalling the change of task ${id}: ${errorText(error)}`);
  }
}

function cancelRequestPath(id: string): string {
  return join(tasksDir(), `${id}.cancel`);
}

/** Records that the task is to be cancelled, until `endCancelRequest`. */
export async function requestCancel(id: string): Promise<void> {
  await writeAtomic(cancelRequestPath(id), "");
}

export function isCancelRequested(id: string): boolean {
  return existsSync(cancelRequestPath(id));
}

export async function endCancelRequest(id: string): Promise<void> {
  await rm(cancelRequestPath(id), { force: true });
}

export async function writeTask(record: TaskRecord): Promise<void> {
  await writeAtomic(taskPath(record.id), `${JSON.stringify(record, null, 2)}\n`);
}

/** The record in `<id>.json`. Throws an `Error` naming the file when `id` is no task id or the file is invalid. */
export async function readTask(id: string): Promise<TaskRecord> {
  const path = taskPath(id);
  if (!TASK_ID.test(id)) throw new Error(`${path}: ${id} is not a task id`);
  try {
    const record = JSON.parse(await readFile(path, "utf8")) as TaskRecord;
    if (record.id !== id) throw new Error(`id ${String(record.id)} is not the file's name`);
    return record;
  } catch (error) {
    throw new Error(`${path}: ${errorText(error)}`, { cause: error });
  }
}

/** The task's record; null only when none is stored. Any other failure throws as `readTask`. */
export async function readStoredTask(id: string): Promise<TaskRecord | null> {
  try {
    return await readTask(id);
  } catch (error) {
    const cause = (error as Error).cause as NodeJS.ErrnoException | undefined;
    if (cause?.code === "ENOENT") return null;
    throw error;
  }
}

/** Stores the `/factory start ...` command of a new task; call it before its first `writeTask`: no record exists without one. */
export async function writeTaskStart(id: string, command: string): Promise<void> {
  await writeAtomic(taskStartPath(id), command);
}

/** The task's `/factory start ...` command, sent again by a retry of a task without a state: the record's own `start`, else the content of `<id>.start`; an empty one counts as missing. */
export async function taskStart(record: Pick<TaskRecord, "id" | "start">): Promise<string> {
  const path = taskStartPath(record.id);
  const start = nonEmpty(record.start) ?? nonEmpty(await ifMissing(readFile(path, "utf8"), ""));
  if (start === undefined) throw new FactoryError("not_found", `task ${record.id} has no start command: none in its record and none in ${path}`);
  return start;
}

/** The ids the task files are named by, whether or not they hold a valid record. */
async function storedTaskIds(): Promise<string[]> {
  const names = await ifMissing(readdir(tasksDir()), []);
  return names.filter((name) => name.endsWith(".json")).map((name) => name.slice(0, -".json".length));
}

/** The records of the tasks `ids`, oldest first, reading no other; a missing or invalid one is left out. */
async function readTasks(ids: readonly string[]): Promise<TaskRecord[]> {
  const records = await Promise.all(ids.map((id) => readTask(id).catch(() => undefined)));
  return records.filter((record) => record !== undefined).sort((a, b) => a.createdAt.localeCompare(b.createdAt));
}

/** Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`, to choose them by origin, wave, repo or tag `indexedTasks`. */
export async function listTasks(repo?: string): Promise<TaskRecord[]> {
  const records = await readTasks(await storedTaskIds());
  return repo === undefined ? records : records.filter((record) => record.repo === repo);
}

/** The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out. */
export async function tasksWithIds(ids: readonly string[]): Promise<Map<string, TaskRecord>> {
  return new Map((await readTasks(ids)).map((record) => [record.id, record]));
}

/** Every task's index line, in no order; reads only the records the index lacks, and adds them to it. An invalid record is left out. */
export async function indexedTasks(): Promise<IndexedTask[]> {
  const storedIds = await storedTaskIds();
  const lines = await readJsonl<IndexedTask>(taskIndexPath());
  const completeLines = lines.filter((line) => line.tag !== undefined);
  const indexed = new Map(completeLines.map((task) => [task.id, task]));
  const missingRecords = await readTasks(storedIds.filter((id) => !indexed.has(id)));
  const added = missingRecords.map(({ id, origin, wave, repo, tag }): IndexedTask => ({ id, origin, wave, repo, tag }));
  if (added.length > 0) await appendToIndex(added);
  for (const task of added) indexed.set(task.id, task);
  return storedIds.flatMap((id) => indexed.get(id) ?? []);
}

async function appendToIndex(tasks: readonly IndexedTask[]): Promise<void> {
  await mkdir(dirname(taskIndexPath()), { recursive: true });
  await appendFile(taskIndexPath(), tasks.map((task) => `${JSON.stringify(task)}\n`).join(""));
}

/** The record of the task whose id is `id` or starts with it, reading only the records that match; errors as `byId`. */
export async function taskByIdOrPrefix(id: string): Promise<TaskRecord> {
  const wanted = nonEmpty(id)?.trim() ?? "";
  const matchingIds = TASK_ID.test(wanted) ? [wanted] : (await storedTaskIds()).filter((stored) => stored.startsWith(wanted));
  return byId(await readTasks(matchingIds), (task) => task.id, wanted, "task");
}

/** The record of the task whose Pi session is `sessionId`. Reads every record: for a user's own Pi, which knows no task id; else `readTask`. */
export async function sessionTask(sessionId: string): Promise<TaskRecord | undefined> {
  return (await listTasks()).find((task) => task.sessionId === sessionId);
}

/** Removes the record, its start command, its runner log, its lock and its markers. The branch and session file stay. */
export async function removeTask(id: string): Promise<void> {
  await rm(taskPath(id), { force: true });
  await rm(taskStartPath(id), { force: true });
  await rm(taskLogPath(id), { force: true });
  await rm(taskLockPath(id), { force: true });
  await rm(taskChangedPath(id), { force: true });
  await rm(taskPiPath(id), { force: true });
  await endTaskLaunch(id);
  await endCancelRequest(id);
}

/** Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it. */
export async function lockTask(id: string): Promise<void> {
  await lockFile(taskLockPath(id), `task ${id.slice(0, 8)} is busy: another factory action, its runner or a Pi that has the task open holds it, try again once it has ended`);
}

/**
 * `lockTask` for a user's Pi session that works the task itself. Its process may name the session in its arguments, as
 * a runner does, so it says who it is before it holds the lock.
 */
export async function lockTaskInPi(id: string): Promise<void> {
  const isHeld = await lockHeld(taskLockPath(id));
  if (!isHeld) await markOwnProcess(taskPiPath(id));
  await lockTask(id);
}

/** `lockTask` for the process that launches the task: call it before the task's first `writeTask`, and `endTaskLaunch` once its runner has the lock. */
export async function lockTaskForLaunch(id: string): Promise<void> {
  await lockTask(id);
  await markOwnProcess(taskLaunchPath(id));
}

/** Removes the launch's mark: a later action of this process under the task's lock is no launch. */
export async function endTaskLaunch(id: string): Promise<void> {
  await rm(taskLaunchPath(id), { force: true });
}

async function markOwnProcess(markPath: string): Promise<void> {
  await writeAtomic(markPath, `${process.pid} ${await procStart(process.pid)}`);
}

/**
 * Whether a user's Pi session holds the task's lock (`lockTaskInPi`): it works the task, and there is no runner. The mark
 * a crashed Pi left is of a process that does not hold the lock.
 */
export async function isHeldByPi(id: string): Promise<boolean> {
  return isHeldByMarkedProcess(id, taskPiPath(id));
}

/** Whether the process that launches the task (`lockTaskForLaunch`) still holds its lock: no runner has it yet. False once that process died. */
export async function isBeingLaunched(id: string): Promise<boolean> {
  return isHeldByMarkedProcess(id, taskLaunchPath(id));
}

/** Whether the task's lock is held by the live process the mark at `markPath` names. */
async function isHeldByMarkedProcess(id: string, markPath: string): Promise<boolean> {
  const holder = await lockHolderPid(taskLockPath(id));
  if (holder === null) return false;
  const [pid, startTime] = (await ifMissing(readFile(markPath, "utf8"), "")).split(" ");
  return Number(pid) === holder && startTime === (await procStart(holder));
}
