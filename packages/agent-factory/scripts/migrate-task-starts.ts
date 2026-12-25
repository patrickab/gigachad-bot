/**
 * One-time script of a promotion (`src/release.ts`): moves the start command of every old task record from its inline
 * `start` into `<task id>.start` (contract task-records), so listings no longer parse it.
 * - Each record is rewritten under its task's lock, the start file first: no record ever lacks its command
 * - Left inline, which `taskStart` still reads: a task whose lock is held, and one whose wave is not final or cannot be
 *   read. A live wave runner of an older release retries its tasks with its own code, which may know only the field
 * - A second run finds only the records left inline
 * Run: `bun scripts/migrate-task-starts.ts`; prints how many records it rewrote and how many it skipped
 */
import { unlockFile } from "../src/base/lock.ts";
import { isBusy, nonEmpty } from "../src/base/util.ts";
import { listTasks, lockTask, taskLockPath, tasksWithIds, writeTask, writeTaskStart, type TaskRecord } from "../src/task/tasks.ts";
import { waveFinal } from "../src/wave/wave-record.ts";
import { readWave } from "../src/wave/wave-store.ts";

const hasInlineStart = (record: TaskRecord): boolean => nonEmpty(record.start) !== undefined;

/** Whether no wave runner can retry the task any more; a wave that cannot be read may still have one. */
async function isWaveOver({ wave }: TaskRecord): Promise<boolean> {
  if (wave === null) return true;
  return readWave(wave).then(
    ({ fold }) => waveFinal(fold.stage),
    () => false,
  );
}

/** Moves the task's command out of its record, read again under the lock; answers whether it did. */
async function moveStart(id: string): Promise<boolean> {
  try {
    await lockTask(id);
  } catch (error) {
    if (isBusy(error)) return false;
    throw error;
  }
  try {
    const record = (await tasksWithIds([id])).get(id);
    if (record === undefined || !hasInlineStart(record) || !(await isWaveOver(record))) return false;
    const { start, ...withoutStart } = record;
    await writeTaskStart(id, start!);
    await writeTask(withoutStart);
    return true;
  } finally {
    await unlockFile(taskLockPath(id));
  }
}

const oldRecords = (await listTasks()).filter(hasInlineStart);
let rewrittenCount = 0;
for (const { id } of oldRecords) if (await moveStart(id)) rewrittenCount += 1;
console.log(`task starts: ${rewrittenCount} rewritten, ${oldRecords.length - rewrittenCount} skipped`);
