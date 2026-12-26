/**
 * The one-time script `migrate-task-starts.ts` as a promotion runs it: a process of its own on the factory home of a
 * temp dir, over tasks and waves written there.
 * Never name this file `migrate-*`: a promotion runs every added script of that name (`ONE_TIME_SCRIPT`, `src/release.ts`).
 */
import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { unlockFile } from "../src/base/lock.ts";
import { restoreEnv } from "../src/base/base-test-kit.ts";
import { lockTask, readTask, taskLockPath, tasksDir, taskStart, writeTask, type TaskRecord } from "../src/task/tasks.ts";
import { appendWaveEvent, createWave, wavePath } from "../src/wave/wave-store.ts";

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-migrate-starts-test-")));
const savedEnv = { ...process.env };
process.env.PI_CODING_AGENT_DIR = join(scratch, "agent");
process.env.MEMORY_STORE_ROOT = join(scratch, "stores");

afterAll(() => {
  restoreEnv(savedEnv);
  rmSync(scratch, { recursive: true, force: true });
});

const CREATED_AT = "2026-01-01T00:00:00.000Z";
const uuid = (n: number): string => `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
const command = (id: string): string => `/factory start {"request":"task ${id}"}`;

async function declareWave(n: number): Promise<string> {
  const id = uuid(n);
  await createWave({ id, repo: "/repo", tag: `team/w${n}`, plan: null, title: "feat: Wave", request: "r", branch: `wave-${n}`, target: "main", base: "abc", origin: null, createdAt: CREATED_AT, overrides: {} });
  return id;
}

/** Writes a task as an older release did, its start command inline. */
async function writeOldTask(n: number, wave: string | null): Promise<TaskRecord> {
  const id = uuid(n);
  const record: TaskRecord = { id, repo: "/repo", branch: `task-${n}`, title: "feat: t", sessionId: `session-${n}`, sessionDir: scratch, createdAt: CREATED_AT, tag: "team", plan: null, wave, origin: null, start: command(id) };
  await writeTask(record);
  return record;
}

async function runScript(): Promise<string> {
  const script = Bun.spawn(["bun", join(import.meta.dir, "migrate-task-starts.ts")], { env: { ...process.env }, stdout: "pipe", stderr: "inherit" });
  const output = await new Response(script.stdout).text();
  expect(await script.exited).toBe(0);
  return output;
}

/** Every file of the tasks directory with its content. */
const storedFiles = () => Object.fromEntries(readdirSync(tasksDir()).map((name) => [name, readFileSync(join(tasksDir(), name), "utf8")]));

test("old records are rewritten once; a held task and one of an open or unreadable wave keep the inline command", async () => {
  const [merged, open, unreadable] = [await declareWave(11), await declareWave(12), await declareWave(13)];
  await appendWaveEvent(merged, { kind: "stage", stage: "merged", reason: null });
  writeFileSync(wavePath(unreadable), "no log\n");
  const movable = [await writeOldTask(1, null), await writeOldTask(2, merged)];
  const held = await writeOldTask(3, null);
  const kept = [held, await writeOldTask(4, open), await writeOldTask(5, unreadable), await writeOldTask(6, uuid(14))];
  await lockTask(held.id);

  try {
    expect(await runScript()).toContain("2 rewritten, 4 skipped");
    for (const { start, ...withoutStart } of movable) {
      const record = await readTask(withoutStart.id);
      expect(record).toEqual(withoutStart);
      expect(await taskStart(record)).toBe(start!);
    }
    for (const record of kept) expect(await readTask(record.id)).toEqual(record);

    const afterFirstRun = storedFiles();
    const startFiles = Object.keys(afterFirstRun).filter((name) => name.endsWith(".start"));
    expect(startFiles.sort()).toEqual(movable.map(({ id }) => `${id}.start`));
    expect(await runScript()).toContain("0 rewritten, 4 skipped");
    expect(storedFiles()).toEqual(afterFirstRun);
  } finally {
    await unlockFile(taskLockPath(held.id));
  }
});
