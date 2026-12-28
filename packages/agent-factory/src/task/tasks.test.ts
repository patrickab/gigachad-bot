import { afterAll, beforeEach, describe, expect, spyOn, test } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import * as fsPromises from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { indexedTasks, listTasks, lockTask, readTask, removeTask, signalTaskChanged, taskLockPath, taskLogPath, tasksDir, taskStart, writeTask, writeTaskStart, type TaskRecord } from "./tasks.ts";
import { tasksIn } from "./task-views.ts";
import { unlockFile } from "../base/lock.ts";
import { restoreEnv } from "../base/base-test-kit.ts";

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-tasks-test-")));
const savedEnv = { ...process.env };
process.env.PI_CODING_AGENT_DIR = join(scratch, "agent");

afterAll(() => {
  restoreEnv(savedEnv);
  rmSync(scratch, { recursive: true, force: true });
});

beforeEach(() => {
  rmSync(join(scratch, "agent"), { recursive: true, force: true });
});

/** A task id of the shape `crypto.randomUUID` makes, `n` in its last digits. */
function uuid(n: number): string {
  return `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
}
const ONE = uuid(1);

function record(id: string, overrides: Partial<TaskRecord> = {}): TaskRecord {
  return {
    id,
    repo: "/repo/a",
    branch: `task-${id}`,
    title: `Task ${id}`,
    sessionId: `session-${id}`,
    sessionDir: join(scratch, "sessions"),
    createdAt: "2026-01-01T00:00:00.000Z",
    tag: "team",
    plan: null,
    wave: null,
    origin: null,
    ...overrides,
  };
}

describe("task records", () => {
  test("listTasks: oldest first, filtered by repo, skips invalid, foreign and temp files", async () => {
    const [late, early, other] = [uuid(2), uuid(3), uuid(4)];
    await writeTask(record(late, { createdAt: "2026-03-01T00:00:00.000Z" }));
    await writeTask(record(early, { createdAt: "2026-02-01T00:00:00.000Z" }));
    await writeTask(record(other, { repo: "/repo/b" }));
    writeFileSync(join(tasksDir(), `${uuid(5)}.json`), "{");
    writeFileSync(join(tasksDir(), "x.json.1.tmp"), "{}");
    writeFileSync(join(tasksDir(), `${uuid(7)}.json`), JSON.stringify(record("../../x")));
    writeFileSync(join(tasksDir(), `${uuid(8)}.json`), JSON.stringify(record(uuid(9))));
    expect((await listTasks()).map((task) => task.id)).toEqual([other, early, late]);
    expect((await listTasks("/repo/a")).map((task) => task.id)).toEqual([early, late]);
  });

  test("removeTask removes the record, its start command, its log, its lock and its marker, and tolerates a missing one", async () => {
    await writeTaskStart(ONE, "/factory start {}");
    await writeTask(record(ONE));
    writeFileSync(taskLogPath(ONE), "log");
    await lockTask(ONE);
    signalTaskChanged(ONE);
    await removeTask(ONE);
    expect(readdirSync(tasksDir())).toEqual([]);
    await removeTask(ONE);
  });
});

describe("task index", () => {
  const [first, second] = [uuid(2), uuid(3)];
  const indexPath = () => join(tasksDir(), "index", "records.jsonl");
  const firstEntry = { id: first, origin: "session-a", wave: "wave-a", repo: "/repo/a", tag: "team/a" };
  const secondEntry = { id: second, origin: null, wave: null, repo: "/repo/b", tag: "other" };
  const byIds = async () => (await indexedTasks()).sort((a, b) => a.id.localeCompare(b.id));

  beforeEach(async () => {
    for (const { id, ...fields } of [firstEntry, secondEntry]) await writeTask(record(id, fields));
  });

  test("without a file it names every valid record by id, origin, wave, repo and tag; a second reader appends nothing", async () => {
    writeFileSync(join(tasksDir(), `${uuid(5)}.json`), "{");
    expect(await byIds()).toEqual([firstEntry, secondEntry]);
    const written = readFileSync(indexPath(), "utf8");
    expect(await byIds()).toEqual([firstEntry, secondEntry]);
    expect(readFileSync(indexPath(), "utf8")).toBe(written);
  });

  test("it adds the records it lacks and reads none it holds", async () => {
    await removeTask(second);
    await indexedTasks();
    await writeTask(record(second, { repo: "/repo/b", tag: "other" }));
    writeFileSync(join(tasksDir(), `${first}.json`), "{");
    expect(await byIds()).toEqual([firstEntry, secondEntry]);
  });

  test("a line cut short, also one the next append continued, costs only its own tasks a second read", async () => {
    mkdirSync(join(tasksDir(), "index"), { recursive: true });
    writeFileSync(indexPath(), `${JSON.stringify(firstEntry)}\n{"id":"${second}","ori`);
    expect(await byIds()).toEqual([firstEntry, secondEntry]);
    expect(await byIds()).toEqual([firstEntry, secondEntry]);
    const written = readFileSync(indexPath(), "utf8");
    expect(await byIds()).toEqual([firstEntry, secondEntry]);
    expect(readFileSync(indexPath(), "utf8")).toBe(written);
  });

  test("lines without a tag are completed by reading each record once; a tag's tasks are then answered without reading another tag's", async () => {
    mkdirSync(join(tasksDir(), "index"), { recursive: true });
    const untaggedLines = [firstEntry, secondEntry].map(({ tag: _tag, ...line }) => `${JSON.stringify(line)}\n`).join("");
    writeFileSync(indexPath(), untaggedLines);
    const readFile = spyOn(fsPromises, "readFile");
    const recordReads = () => [first, second].map((id) => readFile.mock.calls.filter(([path]) => path === join(tasksDir(), `${id}.json`)).length);
    try {
      expect(await byIds()).toEqual([firstEntry, secondEntry]);
      // An older release running beside this one goes on adding lines without a tag.
      appendFileSync(indexPath(), untaggedLines);
      expect(await byIds()).toEqual([firstEntry, secondEntry]);
      expect(recordReads()).toEqual([1, 1]);

      expect((await tasksIn(undefined, "team")).map((task) => task.id)).toEqual([first]);
      expect(recordReads()).toEqual([2, 1]);
    } finally {
      readFile.mockRestore();
    }
  });

  test("a removed task is not answered", async () => {
    await indexedTasks();
    await removeTask(first);
    expect(await byIds()).toEqual([secondEntry]);
  });
});

describe("task start command", () => {
  const command = '/factory start {"title":"feat: a"}';

  test("is read from the task's own file", async () => {
    await writeTaskStart(ONE, command);
    await writeTask(record(ONE));
    expect(await taskStart(record(ONE))).toBe(command);
  });

  test("without that file it fails and names the task", async () => {
    await expect(taskStart(record(ONE))).rejects.toThrow(ONE);
  });

  test("a finished record with the old inline field is still read", async () => {
    const oldRecord = { ...record(ONE), start: command };
    await writeTask(oldRecord);
    expect(await listTasks()).toEqual([oldRecord]);
    expect(await readTask(ONE)).toEqual(oldRecord);
  });
});

describe("task lock", () => {
  test("one holder at a time; this process holds it until it unlocks", async () => {
    await lockTask(ONE);
    await expect(lockTask(ONE)).rejects.toMatchObject({ code: "busy" });
    await unlockFile(taskLockPath(ONE));
    expect(existsSync(taskLockPath(ONE))).toBe(false);
  });

  test("a lock whose holder no longer runs is taken over; unlock leaves another holder's lock alone", async () => {
    mkdirSync(tasksDir(), { recursive: true });
    writeFileSync(taskLockPath(ONE), "2147483646 0\n");
    await lockTask(ONE);
    writeFileSync(taskLockPath(ONE), "1 0\n");
    await unlockFile(taskLockPath(ONE));
    expect(readFileSync(taskLockPath(ONE), "utf8")).toBe("1 0\n");
  });
});
