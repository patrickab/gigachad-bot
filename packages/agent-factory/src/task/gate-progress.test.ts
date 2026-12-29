/** The progress of running gates (contract gate-progress): both ways a gate reports, and the published state. */
import { describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdir, readdir, readFile, rm, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { factoryHome } from "../base/home.ts";
import { runCommand } from "../base/run.ts";
import { pytestProgress, reportedProgress, trackGates, withTestProgress, type StepProgress } from "./gate-progress.ts";
import { runGates } from "./gates.ts";

const publishedPath = (id: string) => join(factoryHome(), "gate-progress", `${id}.json`);

describe("reportedProgress", () => {
  test.each([
    ["120/340 test files\n", { done: 120, total: 340, unit: "test files" }],
    ["3/7", { done: 3, total: 7, unit: "tests" }],
    ["", null],
    ["8/7", null],
    ["0/0", null],
    ["almost", null],
  ])("%j", (text, expected) => expect(reportedProgress(text)).toEqual(expected));
});

describe("pytestProgress", () => {
  test("counts what was collected, also with xdist and with a line torn between chunks", () => {
    const plain = pytestProgress();
    expect(plain("collected 200 items / 100 desel")).toBeNull();
    expect(plain("ected / 100 selected\n\ntests/test_a.py ....  [ 4")).toBeNull();
    expect(plain("2%]\n")).toEqual({ done: 42, total: 100, unit: "tests" });
    expect(pytestProgress()("8 workers [120 items]\n..... [ 50%]\n")).toEqual({ done: 60, total: 120, unit: "tests" });
  });

  test("reads the count style, and claims nothing while pytest shows no progress", () => {
    expect(pytestProgress()("collected 340 items\n\ntest_a.py .... [ 40/340]\n")).toEqual({ done: 40, total: 340, unit: "tests" });
    expect(pytestProgress()("collected 340 items\n\ntest_a.py ....\n")).toBeNull();
  });

  test("knows only the share of a quiet run, nothing of other output, and starts over with the next run", () => {
    expect(pytestProgress()("....... [ 42%]\n")).toEqual({ done: 42, total: 100, unit: "%" });
    expect(pytestProgress()("compiling\n")).toBeNull();
    expect(pytestProgress()("collected 10 items\n... [100%]\ncollected 20 items\n")).toEqual({ done: 0, total: 20, unit: "tests" });
  });
});

test("a gate's file wins over its output, and the state is gone after the end", async () => {
  const id = crypto.randomUUID();
  const gates = [["true"], ["sh", "-c", 'echo "3/4 suites" > "$FACTORY_PROGRESS"; sleep 1.3; echo "x [ 10%]"; sleep 0.1']];
  const tracker = await trackGates(id, [["lint"], ...gates]);
  const seen: StepProgress[] = [];
  const run = await runGates(gates, {
    root: tmpdir(),
    recordAs: { kind: "task", wave: null, plan: null, task: null },
    exec: runCommand,
    cleanup: runCommand,
    gatesQueue: [],
    stop: () => false,
    onProgress: (step) => {
      seen.push(step);
      tracker.from(1)(step);
    },
  });
  expect(run.verdict).toBe("passed");
  expect(seen.flatMap(({ tests }) => tests ?? [])).toEqual([{ done: 3, total: 4, unit: "suites" }]);
  tracker.status("queued for merge, 1 ahead");
  // Writes follow each other: the last one is there once a later one could be.
  await Bun.sleep(100);
  expect(JSON.parse(await readFile(publishedPath(id), "utf8"))).toMatchObject({ gates: ["lint", ...gates.map((argv) => argv.join(" "))], finished: 3, startedAt: null, tests: null, status: "queued for merge, 1 ahead", tookMs: [null, expect.any(Number), expect.any(Number)] });
  await tracker.end();
  expect(existsSync(publishedPath(id))).toBe(false);
});

test("a gate runs without progress when no temp folder can be made", async () => {
  const usual = process.env.TMPDIR;
  process.env.TMPDIR = "/nonexistent";
  try {
    expect(await withTestProgress(() => undefined, async ({ env }) => env)).toEqual({});
  } finally {
    if (usual === undefined) delete process.env.TMPDIR;
    else process.env.TMPDIR = usual;
  }
});

test("a new run removes what a killed one left long ago, not what may still run", async () => {
  const dir = join(factoryHome(), "gate-progress");
  const [old, recent, id] = [crypto.randomUUID(), crypto.randomUUID(), crypto.randomUUID()];
  await mkdir(dir, { recursive: true });
  for (const name of [old, recent]) await writeFile(join(dir, `${name}.json`), "{}");
  const longAgo = new Date(Date.now() - 8 * 24 * 60 * 60_000);
  await utimes(join(dir, `${old}.json`), longAgo, longAgo);
  const tracker = await trackGates(id, []);
  const names = await readdir(dir);
  expect(names).toContain(`${recent}.json`);
  expect(names).not.toContain(`${old}.json`);
  await tracker.end();
  await rm(join(dir, `${recent}.json`));
});
