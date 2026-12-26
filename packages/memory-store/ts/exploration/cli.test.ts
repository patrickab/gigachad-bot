/** `memory-store exploration ...` as its own processes: concurrent finders, the way to a report, and exit codes. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { listExplorations, readFindings } from "./index.ts";

const MAIN_PATH = join(import.meta.dir, "..", "cli", "main.ts");
const EXPLORATION = "shop/explorations/locking";
const START = { goal: "Find lost writes", yardstick: "A user loses data", repository: "shop" };
const PROPOSAL = {
  title: "Lock leaks", category: "bug", impact: "high", problem: "no `finally`, \"never\" freed",
  evidence: [{ file: "src/store.ts", line: 42 }, { command: "ls *.lock", output: "a.lock" }],
};
const CONFIRMED = { status: "confirmed", status_reason: "reproduced", gain: "high", complexity: "small" };

let root: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "memory-store-exploration-cli-"));
});
afterEach(async () => {
  await rm(root, { recursive: true, force: true });
});

/** Runs `memory-store exploration <argv>`, with `data` as JSON on stdin. */
async function exploration(argv: string[], data?: unknown, env: Record<string, string> = {}): Promise<{ exitCode: number; stdout: string; stderr: string }> {
  const child = Bun.spawn([process.execPath, MAIN_PATH, "--root", root, "exploration", ...argv], {
    stdin: new TextEncoder().encode(data === undefined ? "" : JSON.stringify(data)), stdout: "pipe", stderr: "pipe",
    env: { ...process.env, ...env },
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

test("a finding names the session it was added from, and a session's list of explorations holds only its own", async () => {
  await exploration(["start", EXPLORATION], START);
  await exploration(["add", EXPLORATION], PROPOSAL, { MEMORY_STORE_SESSION: "session-1", PI_SESSION_ID: "shell" });
  expect((await readFindings(EXPLORATION, { root })).map(({ session }) => session)).toEqual(["session-1"]);
  expect(await listExplorations("shop", { root, sessions: ["session-1", "other"] })).toEqual([EXPLORATION]);
  expect(await listExplorations("shop", { root, sessions: ["other"] })).toEqual([]);

  // An unreadable exploration hides only itself
  await Bun.write(`${root}/shop/explorations/broken/exploration.jsonl`, "no json\n");
  expect(await listExplorations("shop", { root })).toHaveLength(2);
  expect(await listExplorations("shop", { root, sessions: ["session-1"] })).toEqual([EXPLORATION]);
}, 30_000);

test("settle, close and reopen take many findings by number, all or none", async () => {
  await exploration(["start", EXPLORATION], START);
  for (const title of ["one", "two", "three"]) await exploration(["add", EXPLORATION], { ...PROPOSAL, title });
  for (const id of ["1", "2", "3"]) await exploration(["judge", EXPLORATION, id, "--seq", id], CONFIRMED);
  const openFindings = async () => (await exploration(["list", EXPLORATION])).stdout.match(/finding-\d+/g) ?? [];

  const withUnknown = await exploration(["settle", EXPLORATION, "1", "99", "--commit", "abc1234", "--reason", "gone"]);
  expect(withUnknown).toEqual({ exitCode: 1, stdout: "", stderr: expect.stringContaining("finding-99") });
  expect(await openFindings()).toHaveLength(3);

  const withoutCommit = await exploration(["settle", EXPLORATION, "1", "--reason", "gone"]);
  expect(withoutCommit).toMatchObject({ exitCode: 2, stderr: expect.stringContaining("settle needs --commit") });

  const settled = await exploration(["settle", EXPLORATION, "1", "finding-2", "--commit", "abc1234", "--reason", "gone"]);
  expect(settled).toEqual({ exitCode: 0, stdout: "settled finding-1, finding-2\n", stderr: "" });
  expect((await exploration(["close", EXPLORATION, "3", "--reason", "not wanted"])).exitCode).toBe(0);
  expect(await openFindings()).toEqual([]);
  expect((await exploration(["report", EXPLORATION])).stdout).not.toContain("finding-1");
  expect((await exploration(["report", EXPLORATION, "--all"])).stdout).toContain("abc1234");

  const overview = (await exploration(["overview", EXPLORATION])).stdout;
  expect(overview).toContain("- Now: 0 open, 2 settled, 1 closed");
  expect(overview).toContain("not wanted");

  expect((await exploration(["reopen", EXPLORATION, "2", "3"])).exitCode).toBe(0);
  expect(await openFindings()).toEqual(["finding-2", "finding-3"]);
  expect((await exploration(["settle", EXPLORATION, "--commit", "abc1234", "--reason", "gone"])).exitCode).toBe(2);
  expect((await exploration(["close", EXPLORATION, "3"])).exitCode).toBe(2);
}, 30_000);

test("start, add, list, judge and report", async () => {
  const started = await exploration(["start", EXPLORATION, "--data", JSON.stringify(START)]);
  expect(started).toEqual({ exitCode: 0, stdout: expect.stringContaining(EXPLORATION), stderr: "" });
  expect(await exploration(["add", EXPLORATION], PROPOSAL)).toEqual({ exitCode: 0, stdout: "add finding-1 seq 1\n", stderr: "" });
  const { stdout: index } = await exploration(["list", EXPLORATION, "--impact", "high", "--category", "bug", "--status", "proposed"]);
  expect(index).toMatch(/^finding-1 .*places: src\/store\.ts:42, ls \*\.lock$/m);
  expect((await exploration(["list", EXPLORATION, "--impact", "critical"])).stdout).not.toContain("finding-1");
  const { stdout: shown } = await exploration(["list", EXPLORATION, "finding-1"]);
  for (const text of [PROPOSAL.problem, JSON.stringify(PROPOSAL.evidence)]) expect(shown).toContain(text);

  const judge = (seq: string, data: unknown) => exploration(["judge", EXPLORATION, "finding-1", "--seq", seq], data);
  expect((await judge("1", CONFIRMED)).stdout).toBe("edit finding-1 seq 2\n");
  const outdated = await judge("1", { status: "rejected", status_reason: "not seen" });
  expect(outdated).toEqual({ exitCode: 1, stdout: "", stderr: expect.stringMatching(/^error: /) });
  expect((await judge("2", { impact: "critical" })).stdout).toBe("edit finding-1 seq 3\n");

  const report = await exploration(["report", EXPLORATION]);
  expect(report.exitCode).toBe(0);
  expect(report.stdout).toContain("## Critical");
  expect(report.stdout).toContain("1 confirmed");
}, 30_000);

const failures: [string, string[], unknown][] = [
  ["a second start", ["start", EXPLORATION], START],
  ["a refused finding", ["add", EXPLORATION], { ...PROPOSAL, impact: "low" }],
  ["a finding without evidence", ["add", EXPLORATION], { ...PROPOSAL, evidence: [] }],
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
  ["judge", "a", "finding-1", "--seq", "last"], ["add", "a", "--impact", "high"], ["list", "a", "--rank", "high"], ["list", "a", "--bogus"],
];
test.each(usageErrors)("exit 2: %p", async (...argv) => {
  expect(await exploration(argv)).toEqual({ exitCode: 2, stdout: "", stderr: expect.stringMatching(/^usage:/) });
  expect(await readdir(root)).toEqual([]);
});

test("a former duplicate that is confirmed keeps no link to its original", async () => {
  await exploration(["start", EXPLORATION], START);
  for (const title of ["one", "two"]) await exploration(["add", EXPLORATION], { ...PROPOSAL, title });
  await exploration(["judge", EXPLORATION, "2", "--seq", "2"], { status: "duplicate", status_reason: "same", duplicate_of: "finding-1" });
  expect((await exploration(["judge", EXPLORATION, "2", "--seq", "3"], CONFIRMED)).exitCode).toBe(0);
  expect((await exploration(["list", EXPLORATION, "2"])).stdout).not.toContain("finding-1");
});
