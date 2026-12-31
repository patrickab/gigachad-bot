import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";
import * as fsPromises from "node:fs/promises";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { handLockFile, lockFile, lockHeld, lockHolderPid, procStart, unlockFile, withLock } from "./lock.ts";
import { MemoryStoreError } from "./util.ts";

let directory: string;
beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "lock-test-"));
});
afterEach(async () => {
  await rm(directory, { recursive: true, force: true });
});

async function ownLine(): Promise<string> {
  return `${process.pid} ${await procStart(process.pid)}\n`;
}

// Stands for a live foreign holder.
async function initLine(): Promise<string> {
  return `1 ${await procStart(1)}\n`;
}

async function exitedPid(): Promise<number> {
  const child = Bun.spawn(["true"]);
  await child.exited;
  return child.pid;
}

/** A process that was killed and whose parent, which `stop` ends, never collects it. */
async function uncollectedProcess(): Promise<{ line: string; stop: () => void }> {
  const script = "sleep 1000 & echo $!; exec sleep 1000";
  const parent = Bun.spawn(["bash", "-c", script], { stdout: "pipe" });
  const { value } = await parent.stdout.getReader().read();
  const pid = Number(new TextDecoder().decode(value));
  const line = `${pid} ${await procStart(pid)}\n`;
  process.kill(pid, "SIGKILL");
  while (!(await readFile(`/proc/${pid}/stat`, "utf8")).includes(") Z ")) await Bun.sleep(5);
  return { line, stop: () => parent.kill() };
}

async function expectBusy(promise: Promise<unknown>, message?: string): Promise<void> {
  const error = await promise.then(() => null, (caught: unknown) => caught);
  expect(error).toBeInstanceOf(MemoryStoreError);
  expect((error as MemoryStoreError).code).toBe("busy");
  if (message !== undefined) expect((error as MemoryStoreError).message).toBe(message);
}

const FILE_OPERATIONS = ["readFile", "writeFile", "link", "rename", "rm"] as const;

/** Runs `act`; after its n-th file operation (from 1) `afterOperation(n)` runs to its end before `act` goes on. */
async function interleave(act: () => Promise<void>, afterOperation: (operation: number) => Promise<void>): Promise<void> {
  let operationCount = 0;
  let isPaused = false;
  const spies = FILE_OPERATIONS.map((name) => {
    const original = fsPromises[name] as (...args: unknown[]) => Promise<unknown>;
    const pausing = async (...args: unknown[]) => {
      if (isPaused) return original(...args);
      try {
        return await original(...args);
      } finally {
        operationCount += 1;
        isPaused = true;
        await afterOperation(operationCount);
        isPaused = false;
      }
    };
    return spyOn(fsPromises, name).mockImplementation(pausing as never);
  });
  try {
    await act();
  } finally {
    for (const spy of spies) spy.mockRestore();
  }
}

test("a holder that ended holds nothing, also while its parent has not collected it", async () => {
  const path = join(directory, "lock");
  const { line, stop } = await uncollectedProcess();
  try {
    await writeFile(path, line);
    expect(await lockHeld(path)).toBe(false);
    await lockFile(path, "held");
    expect(await lockHolderPid(path)).toBe(process.pid);
  } finally {
    stop();
  }
});

describe("lockFile, lockHeld, unlockFile", () => {
  test("lock, busy, unlock, relock in a new directory", async () => {
    const path = join(directory, "nested", "a.pidlock");
    await lockFile(path, "held");
    expect(await readFile(path, "utf8")).toBe(await ownLine());
    expect(await lockHeld(path)).toBe(true);
    await expectBusy(lockFile(path, "held"), "held");
    await unlockFile(path);
    expect(await Bun.file(path).exists()).toBe(false);
    expect(await lockHeld(path)).toBe(false);
    await lockFile(path, "held");
    const leftovers = (await readdir(join(directory, "nested"))).filter((name) => name.endsWith(".tmp"));
    expect(leftovers).toEqual([]);
  });

  test.each([
    ["a pid that does not run", async () => `${await exitedPid()} 12345\n`],
    ["this pid with a wrong start time", async () => `${process.pid} 0\n`],
    ["an empty file", async () => ""],
  ])("takes over a stale lock: %s", async (_case, content) => {
    const path = join(directory, "a.pidlock");
    await writeFile(path, await content());
    await lockFile(path, "held");
    expect(await readFile(path, "utf8")).toBe(await ownLine());
  });

  test("of several takers of one stale lock exactly one holds it, wherever the others come in between", async () => {
    const staleLine = `${await exitedPid()} 12345\n`;
    const lockNames: string[] = [];
    let firstRivalOperation = 1;
    let operationCount = 0;
    do {
      const lockName = `${firstRivalOperation}.pidlock`;
      const path = join(directory, lockName);
      lockNames.push(lockName);
      await writeFile(path, staleLine);
      let holderCount = 0;
      const take = async () => {
        try {
          await lockFile(path, "held");
          holderCount += 1;
        } catch (error) {
          if (!(error instanceof MemoryStoreError)) throw error;
        }
      };
      await interleave(take, async (operation) => {
        operationCount = operation;
        if (operation >= firstRivalOperation) await take();
      });
      expect({ firstRivalOperation, holderCount }).toEqual({ firstRivalOperation, holderCount: 1 });
      expect(await readFile(path, "utf8")).toBe(await ownLine());
      firstRivalOperation += 1;
    } while (firstRivalOperation <= operationCount);
    expect((await readdir(directory)).sort()).toEqual(lockNames.sort());
  });

  test("a takeover lock a crashed taker left behind does not block the takeover", async () => {
    const path = join(directory, "a.pidlock");
    const staleLine = `${await exitedPid()} 12345\n`;
    await writeFile(path, staleLine);
    await writeFile(`${path}.takeover`, staleLine);
    await lockFile(path, "held");
    expect(await readFile(path, "utf8")).toBe(await ownLine());
    expect(await readdir(directory)).toEqual(["a.pidlock"]);
  });

  test("unlockFile leaves another live holder's lock", async () => {
    const path = join(directory, "a.pidlock");
    const line = await initLine();
    await writeFile(path, line);
    await unlockFile(path);
    expect(await readFile(path, "utf8")).toBe(line);
    await expectBusy(lockFile(path, "held"));
  });
});

describe("lockHolderPid, handLockFile", () => {
  test("a lock's holder is read back as written", async () => {
    const path = join(directory, "a.lock");
    await lockFile(path, "busy");
    expect(await lockHolderPid(path)).toBe(process.pid);
  });

  test.each([["missing", null], ["empty", ""], ["broken", "garbage\n"]])("a %s lock file names no holder", async (_, text) => {
    const path = join(directory, "a.lock");
    if (text !== null) await writeFile(path, text);
    expect(await lockHolderPid(path)).toBeNull();
  });

  test("a handed-over lock names the new holder", async () => {
    const path = join(directory, "a.lock");
    await lockFile(path, "busy");
    await handLockFile(path, 1);
    expect(await readFile(path, "utf8")).toBe(await initLine());
    expect(await lockHolderPid(path)).toBe(1);
  });

  test("handLockFile leaves another holder's lock", async () => {
    const path = join(directory, "a.lock");
    await writeFile(path, await initLine());
    await handLockFile(path, process.pid);
    expect(await readFile(path, "utf8")).toBe(await initLine());
  });
});

describe("withLock", () => {
  test("returns the value or rethrows, and unlocks in both cases", async () => {
    const path = join(directory, "a.pidlock");
    expect(await withLock(path, "held", 1000, async () => 42)).toBe(42);
    expect(await Bun.file(path).exists()).toBe(false);
    const failure = new Error("act failed");
    await expect(withLock(path, "held", 1000, async () => { throw failure; })).rejects.toBe(failure);
    expect(await Bun.file(path).exists()).toBe(false);
  });

  test("gives up on a live holder after waitMs or on abort", async () => {
    const path = join(directory, "a.pidlock");
    await writeFile(path, await initLine());
    let actRuns = 0;
    const act = async () => { actRuns += 1; };
    await expectBusy(withLock(path, "held", 60, act));
    const controller = new AbortController();
    setTimeout(() => controller.abort(), 50);
    const started = Date.now();
    await expectBusy(withLock(path, "held", 30_000, act, controller.signal));
    expect(Date.now() - started).toBeLessThan(5_000);
    expect(actRuns).toBe(0);
  });
});

describe("withLock within one process", () => {
  test("callers of one path run one at a time in call order", async () => {
    const path = join(directory, "a.pidlock");
    const names = ["a", "b", "c", "d"];
    const started: string[] = [];
    const release = new Map<string, () => void>();
    let runningActs = 0;
    let maxRunningActs = 0;
    let nextStart = Promise.withResolvers<string>();
    // The wait limit is far below the time `a` holds the lock: a caller polling the lock file would give up.
    const caller = (name: string) => withLock(path, "held", 10, async () => {
      runningActs += 1;
      maxRunningActs = Math.max(maxRunningActs, runningActs);
      started.push(name);
      const { promise, resolve } = Promise.withResolvers<void>();
      release.set(name, resolve);
      nextStart.resolve(name);
      await promise;
      runningActs -= 1;
    });
    const calls = [caller("a")];
    expect(await nextStart.promise).toBe("a");
    calls.push(...names.slice(1).map(caller));
    await Bun.sleep(50); // the later callers would time out on the held lock file here if they were not queued
    for (const name of names) {
      nextStart = Promise.withResolvers<string>();
      release.get(name)!();
      if (name !== names.at(-1)) await nextStart.promise;
    }
    await Promise.all(calls);
    expect(started).toEqual(names);
    expect(maxRunningActs).toBe(1);
  });

  test("a caller that rejects does not reject the ones behind it", async () => {
    const path = join(directory, "a.pidlock");
    const failure = new Error("act failed");
    const first = withLock(path, "held", 1000, async () => { throw failure; });
    const second = withLock(path, "held", 1000, async () => "second");
    await expect(first).rejects.toBe(failure);
    expect(await second).toBe("second");
  });

  test("an abort while queued rejects at once, skips its act and keeps the order behind it", async () => {
    const path = join(directory, "a.pidlock");
    const events: string[] = [];
    let releaseFirst!: () => void;
    const firstMayEnd = new Promise<void>((resolve) => { releaseFirst = resolve; });
    const first = withLock(path, "held", 1000, async () => {
      await firstMayEnd;
      events.push("first");
    });
    const controller = new AbortController();
    const aborted = withLock(path, "held", 1000, async () => { events.push("aborted"); }, controller.signal);
    const third = withLock(path, "held", 1000, async () => { events.push("third"); });
    const fourth = withLock(path, "held", 1000, async () => { events.push("fourth"); });
    controller.abort();
    await expectBusy(aborted, "held");
    expect(events).toEqual([]);
    releaseFirst();
    await Promise.all([first, third, fourth]);
    expect(events).toEqual(["first", "third", "fourth"]);
  });
});

describe("withLock across processes", () => {
  test("4 processes increment a counter 25 times each without a lost update", async () => {
    const counter = join(directory, "counter");
    const lock = join(directory, "counter.pidlock");
    const worker = join(directory, "worker.ts");
    await writeFile(counter, "0");
    await writeFile(worker, `
import { readFile, writeFile } from "node:fs/promises";
import { withLock } from ${JSON.stringify(join(import.meta.dir, "lock.ts"))};
const [counter, lock] = process.argv.slice(2);
for (let round = 0; round < 25; round += 1) {
  await withLock(lock, "busy", 30000, async () => {
    const value = Number(await readFile(counter, "utf8"));
    await Bun.sleep(0);
    await writeFile(counter, String(value + 1));
  });
}
`);
    const children = Array.from({ length: 4 }, () =>
      Bun.spawn([process.execPath, worker, counter, lock], { stdout: "inherit", stderr: "inherit" }));
    try {
      expect(await Promise.all(children.map((child) => child.exited))).toEqual([0, 0, 0, 0]);
    } finally {
      for (const child of children) child.kill();
    }
    expect(await readFile(counter, "utf8")).toBe("100");
    expect(await Bun.file(lock).exists()).toBe(false);
  }, 60_000);
});
