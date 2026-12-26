/** What is read from the reported findings: which are outdated in a real git repository, and the numbers per category. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  categoryNumbers, outdatedFindings, readReportedFindings, reportFinding, resolveFindings, applyExplainerReport, type Evidence, type Finding,
} from "./index.ts";

let folder: string;
beforeEach(async () => {
  folder = await mkdtemp(join(tmpdir(), "memory-store-reported-reading-"));
});
afterEach(() => rm(folder, { recursive: true, force: true }));

function git(...args: string[]): string {
  const identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"];
  const result = Bun.spawnSync(["git", ...identity, ...args], { cwd: folder });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")}: ${result.stderr.toString()}`);
  return result.stdout.toString().trim();
}

/** Commits the working tree and answers the commit. */
function commitAll(message: string): string {
  git("add", "-A");
  git("commit", "-q", "--allow-empty", "-m", message);
  return git("rev-parse", "HEAD");
}

const seenAt = (id: string, commit: string, ...evidence: Evidence[]) => ({ id, commit, evidence }) as Finding;
const onFile = (file: string): Evidence => ({ file, line: 1 });

test("a finding is outdated once a file of it changed or is gone, or its commit is unknown", async () => {
  git("init", "-q");
  for (const file of ["kept.ts", "changed.ts", "gone.ts"]) await writeFile(join(folder, file), "one\n");
  const seen = commitAll("first");
  await writeFile(join(folder, "changed.ts"), "two\n");
  await rm(join(folder, "gone.ts"));
  commitAll("second");

  const outdated = await outdatedFindings([
    seenAt("kept", seen, onFile("kept.ts")),
    seenAt("changed", seen, onFile("kept.ts"), onFile("./changed.ts")),
    seenAt("gone", seen, onFile("gone.ts")),
    seenAt("newline", seen, onFile("no\nfile.ts")),
    seenAt("unknown commit", "0123456789012345678901234567890123456789", onFile("kept.ts")),
    seenAt("no commit", "", onFile("changed.ts")),
    seenAt("only a command", "0123456", { command: "ls", output: "" }),
  ], folder);
  expect([...outdated]).toEqual(["changed", "gone", "unknown commit"]);
});

test("the same content landed by another commit does not outdate a finding", async () => {
  git("init", "-q", "-b", "main");
  commitAll("base");
  git("switch", "-q", "-c", "task");
  await writeFile(join(folder, "a.ts"), "one\n");
  const seen = commitAll("task work");
  git("switch", "-q", "main");
  git("merge", "-q", "--squash", "task");
  const landed = commitAll("squashed");

  expect(landed).not.toBe(seen);
  expect(await outdatedFindings([seenAt("finding-1", seen, onFile("a.ts"))], folder)).toEqual(new Set());
});

test("each category counts its findings by state, duplicates nowhere", async () => {
  const options = { root: folder };
  const report = (title: string, category = "friction") =>
    reportFinding("shop", { category, title, impact: "high", problem: "p", evidence: [{ file: "a.ts", line: 1 }] }, { session: "s", by: "coder" }, options);
  const log = "shop/explorations/reported";
  const resolve = (id: string, resolution: "fixed" | "obsolete" | "dropped") =>
    resolveFindings(log, [id], { resolution, commit: "abcdef1", reason: "r" }, "user", options);

  for (const title of ["proposed", "proposed", "confirmed", "fixed", "obsolete", "dropped", "rejected", "duplicate"]) await report(title);
  await report("other", "security");
  const explanation = {
    problem: "p", impact: "i", recommended: 0, recommendation: "r", solutions: [{ title: "t", description: "d", effort: "small" as const }],
  };
  const run = { exploration: log, kind: "explain" as const, ids: ["finding-2", "finding-6", "finding-7"], commit: "abcdef1" };
  await applyExplainerReport(run, { findings: [
    { id: "finding-2", outcome: "real", reason: "r", gain: "high", complexity: "small", explanation },
    { id: "finding-6", outcome: "not-real", reason: "r" },
    { id: "finding-7", outcome: "duplicate", reason: "r", duplicate_of: "finding-1" },
  ] }, "explainer", options);
  await resolve("finding-3", "fixed");
  await resolve("finding-4", "obsolete");
  await resolve("finding-5", "dropped");

  expect(categoryNumbers(await readReportedFindings("shop", options))).toEqual({
    friction: { reported: 6, sightings: 8, open: 2, fixed: 2, dismissed: 1, notReal: 1 },
    security: { reported: 1, sightings: 1, open: 1, fixed: 0, dismissed: 0, notReal: 0 },
  });
});
