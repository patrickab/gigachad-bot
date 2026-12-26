/** The one-time import of brainstorm feedback records, run as the script it is against a memory-store root of its own. */
import { expect, test } from "bun:test";
import { readdir, readFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { readReportedFindings } from "memory-store/exploration";
import { memoryStoreRoot } from "../src/base/store.ts";
import { openBrainstorm } from "../src/plan/brainstorm.ts";
import { createPlanStore } from "../src/plan/plan-store.ts";
import { makeRepo, useCoreFixture } from "../src/task/core-test-kit.ts";
import { createWave } from "../src/wave/wave-store.ts";

useCoreFixture();

async function runImport(...flags: string[]): Promise<string> {
  const script = Bun.spawn(["bun", join(import.meta.dir, "import-feedback.ts"), ...flags], { env: process.env, stdout: "pipe", stderr: "inherit" });
  const [output, exitCode] = await Promise.all([new Response(script.stdout).text(), script.exited]);
  expect(exitCode).toBe(0);
  return output.trim();
}

/** Every file below the memory-store root with its text. */
async function storedFiles(): Promise<Record<string, string>> {
  const entries = await readdir(memoryStoreRoot(), { recursive: true, withFileTypes: true });
  const paths = entries.filter((entry) => entry.isFile()).map((entry) => join(entry.parentPath, entry.name));
  return Object.fromEntries(await Promise.all(paths.sort().map(async (path) => [path, await readFile(path, "utf8")])));
}

test("feedback records become friction findings once each, the records unchanged and a dry run writing nothing", async () => {
  const repo = makeRepo();
  const repository = basename(repo);
  const { plan } = await createPlanStore(repo, "speed", repo, "chat-1");
  const brainstorm = await openBrainstorm(repo);
  const planRecord = await brainstorm.logs.plan.add({ plan_name: "speed", approved: "no" }, "user");
  const wave = crypto.randomUUID();
  await createWave({ id: wave, repo, tag: "rt/w1", plan, title: "wave", request: "r", branch: "main-rt-w1", target: "main", base: "abc", origin: null, createdAt: new Date().toISOString(), overrides: {} });
  const what = "read the diff twice\nonce per task";
  const first = await brainstorm.logs.feedback.add(
    { kind: "context", what, cost: "2 rounds", suggestion: "cache it", task: "task-1", wave, from: [planRecord.id] },
    "reviewer",
  );
  const records = await brainstorm.logs.feedback.state();

  const filesBefore = await storedFiles();
  expect(await runImport("--dry-run")).toBe(`${repository}: 1 to import, 0 to skip (dry run)`);
  expect(await storedFiles()).toEqual(filesBefore);

  expect(await runImport()).toBe(`${repository}: 1 imported, 0 skipped`);
  const findings = await readReportedFindings(repository);
  expect(findings).toHaveLength(1);
  expect(findings[0]).toMatchObject({
    category: "friction",
    impact: "medium",
    title: "read the diff twice",
    problem: `${what}\n\nCost: 2 rounds\n\nSuggestion: cache it`,
    task: "task-1",
    wave,
    plan,
    chat: "chat-1",
    sightings: [{ chat: "chat-1", task: "task-1", date: first.at }],
  });
  expect(await brainstorm.logs.feedback.state()).toEqual(records);

  expect(await runImport()).toBe(`${repository}: 0 imported, 1 skipped`);
  // Same text as the first: an import is never counted as a repeat of another.
  await brainstorm.logs.feedback.add({ kind: "context", what, wave, from: [planRecord.id] }, "coder");
  expect(await runImport()).toBe(`${repository}: 1 imported, 1 skipped`);
  expect(await readReportedFindings(repository)).toHaveLength(2);
});
