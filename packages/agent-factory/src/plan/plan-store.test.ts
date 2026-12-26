import { afterEach, describe, expect, mock, spyOn, test } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { openBrainstorm } from "./brainstorm.ts";
import { expectError, git } from "../base/base-test-kit.ts";
import { approvedPlanStore, caseDir, makeRepo, startPlanStore, useCoreFixture } from "../task/core-test-kit.ts";
import { callAction } from "../core.ts";
import * as waveStore from "../wave/wave-store.ts";
import { startApprovedPlan } from "./plan-approval.ts";
import { readPlanState } from "./plan-state.ts";
import { planSpecifications, planStoresInLandingOrder, syncPlanCentral } from "./plan-store.ts";

useCoreFixture();
afterEach(() => mock.restore());

describe("planSpecifications", () => {
  test("answers the plan record's specifications of the plan's own repository, [] without one, not_found without a plan record", async () => {
    mkdirSync(join(caseDir, "stores"), { recursive: true });
    const repo = makeRepo(true, "planned");
    const otherRepo = makeRepo(true, "other");
    const idea = await (await openBrainstorm(repo)).logs.idea.add({ title: "an idea" }, "user");
    const own = { title: "feat: own", today: ["T"], requirements: ["R"], constraints: ["C"], from: [idea.id] };
    const { plan, specificationIds } = await approvedPlanStore(repo, [own, { title: "feat: named", repo }, { title: "feat: elsewhere", repo: otherRepo }]);
    await (await openBrainstorm(repo)).logs.specification.add({ plan_name: "another-plan", title: "feat: other plan" }, "user");
    const [ownId, namedId] = specificationIds;
    expect(await planSpecifications(plan.plan)).toEqual([
      { id: ownId!, repo, ...own },
      { id: namedId!, title: "feat: named", repo, today: [], requirements: [], constraints: [], from: [] },
    ]);

    const { plan: withoutSpecifications } = await approvedPlanStore(repo);
    expect(await planSpecifications(withoutSpecifications.plan)).toEqual([]);

    const { plan: withoutRecord } = await startPlanStore(repo);
    await expectError(planSpecifications(withoutRecord), "not_found");
  });
});

test("a plan's stores land in the order of links through after alone, the built-on repository first", async () => {
  mkdirSync(join(caseDir, "stores"), { recursive: true });
  const [repo, builtOnRepo] = [makeRepo(true, "dependent"), makeRepo(true, "built-on")];
  const { plan, specificationIds } = await approvedPlanStore(repo, [{ title: "feat: dependent" }, { title: "feat: built on", repo: builtOnRepo }]);
  const { specification } = (await openBrainstorm(repo)).logs;
  const [dependent, builtOn] = specificationIds as [string, string];
  await specification.edit(dependent, { after: [`${builtOn}: its API`] }, "user", (await specification.get(dependent))!.seq);

  expect((await planStoresInLandingOrder(plan)).map((share) => share.specifications)).toEqual([[builtOn], [dependent]]);
});

describe("the target of a plan's store", () => {
  const cases: { name: string; stored?: string; target: string }[] = [
    { name: "stored with the approval", stored: "release", target: "release" },
    { name: "not stored: the branch checked out at the start", target: "feature" },
  ];
  test.each(cases)("$name", async ({ stored, target }) => {
    // The plan's wave is declared without its runner, which would start an orchestrator.
    spyOn(waveStore, "pokeWaveRunner").mockResolvedValue();
    spyOn(waveStore, "pokeWave").mockResolvedValue(true);
    mkdirSync(join(caseDir, "stores"), { recursive: true });
    const repo = makeRepo(true, `target-${target}`);
    await callAction("repos.add", {}, { cwd: repo });
    for (const branch of ["release", "feature"]) {
      git(repo, "switch", "--quiet", "-c", branch, "main");
      git(repo, "commit", "--quiet", "--allow-empty", "-m", `feat: ${branch}`);
    }
    const { logs } = await openBrainstorm(repo);
    await logs.specification.add({ plan_name: "p", title: "feat: a" }, "user");
    const { id } = await logs.plan.add({ plan_name: "p", approved: "yes", ...(stored === undefined ? {} : { target: stored }) }, "user");

    await startApprovedPlan(repo, "p", {});

    const plan = (await readPlanState(`${basename(repo)}/p`))!;
    expect(plan.target).toBe(target);
    expect(git(repo, "rev-parse", plan.branch)).toBe(git(repo, "rev-parse", target));
    expect((await logs.plan.get(id))!.target).toBe(target);
  });
});

describe("syncPlanCentral", () => {
  const commit = (cwd: string, file: string, text: string) => {
    writeFileSync(join(cwd, file), text);
    git(cwd, "add", file);
    git(cwd, "commit", "-qm", `feat: ${file}`);
    return git(cwd, "rev-parse", "HEAD");
  };
  const cases: { name: string; central?: [string, string]; target?: [string, string]; moves: "none" | "fast-forward" | "merge"; conflicts: string[] }[] = [
    { name: "up to date", moves: "none", conflicts: [] },
    { name: "no own commits", target: ["landed.txt", "landed\n"], moves: "fast-forward", conflicts: [] },
    { name: "diverged", central: ["planned.txt", "planned\n"], target: ["landed.txt", "landed\n"], moves: "merge", conflicts: [] },
    { name: "conflicting", central: ["a.txt", "planned\n"], target: ["a.txt", "landed\n"], moves: "none", conflicts: ["a.txt"] },
  ];
  test.each(cases)("$name", async ({ name, central, target, moves, conflicts }) => {
    mkdirSync(join(caseDir, "stores"), { recursive: true });
    const repo = makeRepo(true, name.replaceAll(" ", "-"));
    const plan = await startPlanStore(repo);
    const centralBefore = central === undefined ? git(repo, "rev-parse", plan.branch) : commit(plan.worktree, ...central);
    const targetTip = target === undefined ? git(repo, "rev-parse", plan.target) : commit(repo, ...target);

    const synced = await syncPlanCentral(plan);

    const centralAfter = git(repo, "rev-parse", plan.branch);
    const expectedTip = { none: centralBefore, "fast-forward": targetTip, merge: centralAfter }[moves];
    expect(synced).toEqual({ tip: expectedTip, conflicts });
    expect(centralAfter).toBe(expectedTip);
    expect(git(plan.worktree, "rev-parse", "HEAD")).toBe(expectedTip);
    if (moves === "merge") expect(git(repo, "rev-list", "--parents", "-n", "1", centralAfter)).toBe(`${centralAfter} ${centralBefore} ${targetTip}`);
  });
});
