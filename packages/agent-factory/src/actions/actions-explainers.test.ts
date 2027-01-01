/** What the explainer's actions answer and start, for repositories without `factory.yaml`; no agent runs. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdirSync, symlinkSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { isCleanUpRunning, readReportedFindings, reportFinding } from "memory-store/exploration";
import { readQueueRecord, writeQueueRecord } from "../agents/explainer-queue.ts";
import { explainerJob, scoutExplainer } from "../agents/explainers.ts";
import { reportScout, startIdleScouts } from "../agents/scout-test-kit.ts";
import { cancelScout, readScout, scoutAnswerPath, scoutDirOf } from "../agents/scouts.ts";
import { failure, noted, until } from "../base/base-test-kit.ts";
import { factoryHome } from "../base/home.ts";
import { stopJob } from "../base/job.ts";
import { lockHeld } from "../base/lock.ts";
import { SANDBOX_ENV } from "../base/run.ts";
import { callAction } from "../core.ts";
import { caseDir, makeRepo, scratch, useCoreFixture } from "../task/core-test-kit.ts";

useCoreFixture();

const EXPLAINER_RUNNER = explainerJob.runner;
let repo: string;

beforeEach(() => {
  // In place of the queue, whose runs would start agents: it notes its start and holds the lock.
  explainerJob.runner = join(scratch, "idle-explainer-runner.ts");
  writeFileSync(explainerJob.runner, `import { appendFileSync } from "node:fs";\nappendFileSync(process.env.FACTORY_FAKE_PI_LOG!, "explainer {}\\n");\nsetInterval(() => {}, 60_000);\n`);
  repo = makeRepo(false);
});
afterEach(async () => {
  for (const dir of await explainerJob.ids()) await stopJob(explainerJob, dir);
  explainerJob.runner = EXPLAINER_RUNNER;
});

const explainerDir = (repository = repo) => join(factoryHome(), "explainers", basename(repository));
const isJobRunning = (repository = repo) => lockHeld(explainerJob.files(explainerDir(repository)).lock);
const report = (title: string, repository = repo) =>
  reportFinding(basename(repository), { category: "bug", impact: "high", title, problem: "It fails", evidence: [{ file: title, line: 1 }] }, { session: "s", by: "coder" });
const idle = (repository = repo) => ({ repo: repository, running: null, findings: [], waiting: 0, coolingDownUntil: null, cleanUp: null });

test("a repository without findings starts no job, one with a waiting finding starts its own", async () => {
  expect(await callAction("explainers.wake", { repo })).toEqual({ explainers: [idle()] });
  expect(await isJobRunning()).toBe(false);

  await report("a.ts");
  expect(await callAction("explainers.wake", {})).toEqual({ explainers: [{ ...idle(), waiting: 1 }] });
  expect(await isJobRunning()).toBe(true);
});

test("the state names the findings of the run at work and counts the others", async () => {
  await report("a.ts");
  await report("b.ts");
  const exploration = `${basename(repo)}/explorations/reported`;
  const run = { exploration, kind: "explain" as const, ids: ["finding-1"], commit: "abcdef1" };
  await callAction("explainers.wake", { repo });
  await writeQueueRecord(explainerDir(), { ...(await readQueueRecord(explainerDir())), current: { run, agent: "1", startedAt: new Date().toISOString() } });

  expect(await callAction("explainers.get", { repo })).toEqual({ ...idle(), running: "explain", findings: [{ exploration, id: "finding-1" }], waiting: 1 });
});

test("two wakes at once start one job", async () => {
  await report("a.ts");
  await Promise.all([callAction("explainers.wake", { repo }), callAction("explainers.wake", { repo })]);

  await until(() => noted("explainer").length > 0);
  // Time for a second one to show itself.
  await Bun.sleep(200);
  expect(noted("explainer")).toHaveLength(1);
});

test("a clean-up is requested once, and one whose job does not start leaves no request", async () => {
  await report("a.ts");
  const path = process.env.PATH;
  const gitAlone = join(caseDir, "git-alone");
  mkdirSync(gitAlone);
  symlinkSync(Bun.which("git")!, join(gitAlone, "git"));
  process.env.PATH = gitAlone;
  expect((await failure(callAction("explainers.cleanUp", { repo }))).message).toContain("bun is not on PATH");
  process.env.PATH = path;
  expect(await isCleanUpRunning(basename(repo))).toBe(false);

  expect(await callAction("explainers.cleanUp", { repo })).toEqual({ ...idle(), waiting: 1, cleanUp: { since: expect.stringMatching(/Z$/), left: 1 } });
  expect(await isJobRunning()).toBe(true);
  expect((await failure(callAction("explainers.cleanUp", { repo }))).code).toBe("refused");
});

test("a sandbox is answered the state, and starts and requests nothing", async () => {
  await report("a.ts");
  process.env[SANDBOX_ENV] = "";

  expect(await callAction("explainers.wake", { repo })).toEqual({ explainers: [{ ...idle(), waiting: 1 }] });
  expect((await failure(callAction("explainers.cleanUp", { repo }))).code).toBe("refused");
  expect(await isJobRunning()).toBe(false);
  expect(await isCleanUpRunning(basename(repo))).toBe(false);
});

test("a repository whose folder name can hold no findings has nothing waiting and holds back no other", async () => {
  const unnamable = makeRepo(false, ".os");
  await callAction("explainers.wake", { repo });
  await report("a.ts");

  expect(await callAction("explainers.wake", { repo: unnamable })).toEqual({ explainers: [idle(unnamable)] });
  expect(await callAction("explainers.get", { repo: unnamable })).toEqual(idle(unnamable));
  const refusal = await failure(callAction("explainers.cleanUp", { repo: unnamable }));
  expect([refusal.code, refusal.message]).toEqual(["refused", expect.stringContaining(".os")]);
  expect(await callAction("explainers.wake", {})).toEqual({ explainers: [idle(unnamable), { ...idle(), waiting: 1 }] });
  expect(await isJobRunning()).toBe(true);
});

test("a run's agent is a scout on the tier big at the checkout, asked for the findings' outcomes and found again by its id", async () => {
  const stopIdling = startIdleScouts();
  try {
    const id = await scoutExplainer(repo).start("Check finding-1");
    const dir = await scoutDirOf(id);
    expect((await readScout(dir)).declaration).toMatchObject({ role: "scout", agent: { tier: "big" }, answerContract: "finding_outcomes", repo, concern: "Check finding-1", plan: null });

    writeFileSync(scoutAnswerPath(dir), JSON.stringify({ findings: [] }));
    await reportScout(dir, "the report");
    expect(await scoutExplainer(repo).answer(id)).toEqual({ report: "the report", answer: { findings: [] } });

    const cancelled = await scoutExplainer(repo).start("Check finding-2");
    await cancelScout(await scoutDirOf(cancelled));
    await expect(scoutExplainer(repo).answer(cancelled)).rejects.toThrow("cancelled");
  } finally {
    stopIdling();
  }
});

test("the job itself ends once nothing is left to do", async () => {
  explainerJob.runner = EXPLAINER_RUNNER;
  await reportFinding(basename(repo), { category: "bug", impact: "medium", title: "t", problem: "p", evidence: [{ command: "ls", output: "x" }] }, { session: "s", by: "coder" });
  await writeQueueRecord(explainerDir(), { ...(await readQueueRecord(explainerDir())), cleanUpMisses: { [`${basename(repo)}/explorations/reported#finding-1`]: 2 } });
  await callAction("explainers.cleanUp", { repo });

  while (await isJobRunning()) await Bun.sleep(50);
  expect(await callAction("explainers.get", { repo })).toEqual(idle());
  expect(await readReportedFindings(basename(repo))).toMatchObject([{ status: "proposed", closed_by: null }]);
});
