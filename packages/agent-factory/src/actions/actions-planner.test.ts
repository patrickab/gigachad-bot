/** What `planner.start` refuses, over plans written into the wave fixture's home; no run ever starts. */
import { expect } from "bun:test";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { expectError, git } from "../base/base-test-kit.ts";
import { lockFile, unlockFile } from "../base/lock.ts";
import { FactoryError } from "../base/util.ts";
import { callAction } from "../core.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { appendPlannerEvent, plannerJob } from "../plan/planner.ts";
import { caseDir, useWaveFixture } from "../wave/wave-test-kit.ts";

const test = useWaveFixture();

/** A repository with two open plans and a parked one. */
async function plannableRepo(): Promise<string> {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const repo = join(caseDir, "repo");
  mkdirSync(repo);
  git(repo, "init", "--quiet", "-b", "main");
  const { plan } = (await openBrainstorm(repo)).logs;
  for (const name of ["alpha", "beta"]) await plan.add({ plan_name: name, approved: "no" }, "user");
  await plan.add({ plan_name: "shelved", approved: "no", parked: "yes" }, "user");
  return repo;
}

const REFUSALS: { name: string; plans: string[]; code: FactoryError["code"] }[] = [
  { name: "an unknown plan", plans: ["alpha", "absent"], code: "not_found" },
  { name: "a plan that is not open", plans: ["alpha", "shelved"], code: "refused" },
  { name: "fewer than two plans, one named twice included", plans: ["alpha", "alpha"], code: "invalid" },
];
for (const { name, plans, code } of REFUSALS) {
  test(`planner.start refuses ${name} and records no run`, async () => {
    const repo = await plannableRepo();
    await expectError(callAction("planner.start", { repo, plans }), code);
    expect(await callAction("planner.get", { repo })).toEqual({ run: null });
  });
}

test("planner.start refuses a second run at once, naming the one at work", async () => {
  const repo = await plannableRepo();
  const { lock } = plannerJob.files(repo);
  await appendPlannerEvent(repo, { kind: "run", id: "run-at-work", plans: [], request: null, origin: null });
  await lockFile(lock, "the planner is busy"); // this process stands in for the runner
  try {
    await expect(callAction("planner.start", { repo })).rejects.toMatchObject({ code: "busy", message: expect.stringContaining("run-at-work") });
    expect((await callAction("planner.get", { repo })).run).toMatchObject({ id: "run-at-work", state: "running" });
  } finally {
    await unlockFile(lock);
  }
});
