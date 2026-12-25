/** `memory-store exploration ...` as its own processes: concurrent finders, the way to a report, and exit codes. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const MAIN_PATH = join(import.meta.dir, "..", "cli", "main.ts");
const EXPLORATION = "shop/explorations/locking";
const START = { goal: "Find lost writes", yardstick: "A user loses data", repository: "shop" };
const PROPOSAL = {
  title: "Lock leaks", kind: "bug", area: "store", file: "src/store.ts", line: 42, evidence: "no `finally`, \"never\" freed",
  proposed_change: "add a finally", expected_gain: "no blocked writes", added_complexity: "none", rank: "high",
};
const CONFIRMED = { status: "confirmed", status_reason: "reproduced" };

let root: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "memory-store-exploration-cli-"));
});
afterEach(async () => {
  await rm(root, { recursive: true, force: true });
});

/** Runs `memory-store exploration <argv>`, with `data` as JSON on stdin. */
async function exploration(argv: string[], data?: unknown): Promise<{ exitCode: number; stdout: string; stderr: string }> {
  const child = Bun.spawn([process.execPath, MAIN_PATH, "--root", root, "exploration", ...argv], {
    stdin: new TextEncoder().encode(data === undefined ? "" : JSON.stringify(data)), stdout: "pipe", stderr: "pipe",
  });
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited,
  ]);
  return { exitCode, stdout, stderr };
}

test("findings added by several processes at once all stay, each under its own id", async () => {
  await exploration(["start", EXPLORATION], START);
  const titles = Array.from({ length: 8 }, (_, index) => `problem ${index}`);
  const added = await Promise.all(titles.map((title) => exploration(["add", EXPLORATION], { ...PROPOSAL, title })));

  const ids = added.map(({ stdout }) => stdout.split(" ")[1]);
  expect(new Set(ids).size).toBe(titles.length);
  const { stdout: index } = await exploration(["list", EXPLORATION]);
  for (const [position, title] of titles.entries()) {
    const indexLine = index.split("\n").find((shown) => shown.includes(title));
    expect(indexLine).toContain(ids[position]!);
  }
}, 30_000);

test("resolve, list, report and reopen", async () => {
  await exploration(["start", EXPLORATION], START);
  await exploration(["add", EXPLORATION], PROPOSAL);
  await exploration(["judge", EXPLORATION, "finding-1", "--seq", "1"], CONFIRMED);

  const resolved = await exploration(["resolve", EXPLORATION, "finding-1"], { resolution: "fixed", commit: "abc1234", reason: "closed" });
  expect(resolved.exitCode).toBe(0);
  expect((await exploration(["list", EXPLORATION])).stdout).not.toContain("finding-1");
  expect((await exploration(["list", EXPLORATION, "--all"])).stdout).toContain("finding-1");
  expect((await exploration(["report", EXPLORATION])).stdout).not.toContain("finding-1");
  expect((await exploration(["report", EXPLORATION, "--all"])).stdout).toContain("abc1234");

  expect((await exploration(["reopen", EXPLORATION, "finding-1"])).exitCode).toBe(0);
  expect((await exploration(["list", EXPLORATION])).stdout).toContain("finding-1");
  expect((await exploration(["resolve", EXPLORATION])).exitCode).toBe(2);
}, 30_000);

test("start, add, list, judge and report", async () => {
  const started = await exploration(["start", EXPLORATION, "--data", JSON.stringify(START)]);
  expect(started).toEqual({ exitCode: 0, stdout: expect.stringContaining(EXPLORATION), stderr: "" });
  expect(await exploration(["add", EXPLORATION], PROPOSAL)).toEqual({ exitCode: 0, stdout: "add finding-1 seq 1\n", stderr: "" });
  expect((await exploration(["list", EXPLORATION, "--rank", "high", "--status", "proposed"])).stdout).toContain("finding-1");
  expect((await exploration(["list", EXPLORATION, "--rank", "critical"])).stdout).not.toContain("finding-1");
  expect((await exploration(["list", EXPLORATION, "finding-1"])).stdout).toContain(PROPOSAL.evidence);

  const judge = (seq: string, data: unknown) => exploration(["judge", EXPLORATION, "finding-1", "--seq", seq], data);
  expect((await judge("1", CONFIRMED)).stdout).toBe("edit finding-1 seq 2\n");
  const outdated = await judge("1", { status: "rejected", status_reason: "not seen" });
  expect(outdated).toEqual({ exitCode: 1, stdout: "", stderr: expect.stringMatching(/^error: /) });
  expect((await judge("2", { rank: "critical" })).stdout).toBe("edit finding-1 seq 3\n");

  const report = await exploration(["report", EXPLORATION]);
  expect(report.exitCode).toBe(0);
  expect(report.stdout).toContain("## Critical");
  expect(report.stdout).toContain("1 confirmed");
}, 30_000);

const failures: [string, string[], unknown][] = [
  ["a second start", ["start", EXPLORATION], START],
  ["a refused finding", ["add", EXPLORATION], { ...PROPOSAL, rank: "low" }],
  ["data that is no object", ["add", EXPLORATION], [PROPOSAL]],
  ["data that is no JSON", ["add", EXPLORATION, "--data", "{"], undefined],
  ["no exploration at the path", ["report", "absent"], undefined],
];
test.each(failures)("exit 1: %s", async (_name, argv, data) => {
  await exploration(["start", EXPLORATION], START);
  expect(await exploration(argv, data)).toEqual({ exitCode: 1, stdout: "", stderr: expect.stringMatching(/^error: /) });
});

const usageErrors: string[][] = [
  [], ["frobnicate"], ["report"], ["report", "a", "b"], ["judge", "a", "--seq", "1"], ["judge", "a", "finding-1"],
  ["judge", "a", "finding-1", "--seq", "last"], ["add", "a", "--rank", "high"], ["list", "a", "--bogus"],
];
test.each(usageErrors)("exit 2: %p", async (...argv) => {
  expect(await exploration(argv)).toEqual({ exitCode: 2, stdout: "", stderr: expect.stringMatching(/^usage:/) });
  expect(await readdir(root)).toEqual([]);
});
