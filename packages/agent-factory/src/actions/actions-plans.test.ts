/**
 * `plans.get` (`actions-plans.ts`): its agent text, one line per specification by default and the whole plan document
 * with `full`, and the plan's standing in its answer and in the error for a plan without a store.
 */
import { expect } from "bun:test";
import { basename } from "node:path";
import { actionView } from "./factory-tool.ts";
import { ANSWER_VERSIONS, type PlanAnswer } from "../answers.ts";
import { callAction } from "../core.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { caseTests, failure, git } from "../base/base-test-kit.ts";
import { appendWaveEvent, createWave } from "../wave/wave-store.ts";
import { declaration } from "../wave/wave-test-kit.ts";
import { useCoreFixture } from "../task/core-test-kit.ts";
import { registeredRepo } from "./actions-test-kit.ts";

useCoreFixture();
const test = caseTests();

const SPECIFICATION_COUNT = 12;
const DEFAULT_TEXT_LIMIT_CHARS = 3000;
const LONG_REQUIREMENT = "a requirement long enough that a dozen of them fill several thousand characters. ".repeat(5);

function planWithLongSpecifications(): PlanAnswer {
  const specifications = Array.from({ length: SPECIFICATION_COUNT }, (_, index) => ({
    id: `specification-${index + 1}`,
    title: `feat: part ${index + 1}`,
    repo: "/home/me/git/app",
    today: ["Nothing yet."],
    requirements: [LONG_REQUIREMENT],
    constraints: [],
    from: [],
    cost: 1.5,
    waves: [`app/w${index + 1}`],
  }));
  const waves = specifications.map((specification, index) => ({
    id: `0000000${index}-0000-4000-8000-000000000000`,
    tag: `app/w${index + 1}`,
    title: specification.title,
    stage: "merged" as const,
    specifications: [specification.id],
    cost: 1.5,
    tasks: [{ key: "build", title: specification.title, state: "done" as const, commit: null, files: ["src/a.ts"] }],
  }));
  return { version: ANSWER_VERSIONS["plans.get"], plan: "/home/me/git/app/plan", stage: "open", landed: null, landingFailure: null, minorsWaves: [], standing: { state: "running", why: null, after: [] }, specifications, waves, unknown: [] };
}

test("plans.get's text lists each specification on one line by default and the whole plan document with full", () => {
  const plan = planWithLongSpecifications();
  const { text: defaultText } = actionView("plans.get", { plan: plan.plan }, plan);
  const { text: fullText } = actionView("plans.get", { plan: plan.plan, full: true }, plan);

  const specificationLines = defaultText.split("\n").filter((line) => /specification-\d+/.test(line));
  expect(specificationLines).toHaveLength(SPECIFICATION_COUNT);
  expect(defaultText).not.toContain(LONG_REQUIREMENT.trim());
  expect(defaultText.length).toBeLessThan(DEFAULT_TEXT_LIMIT_CHARS);
  for (const specification of plan.specifications) expect(fullText).toContain(`## ${specification.id}: ${specification.title}`);
  expect(fullText).toContain(LONG_REQUIREMENT.trim());
});

test("plans.get answers a started plan's standing, and its error for an approved plan without a store says what holds it back", async () => {
  const repo = await registeredRepo();
  const { logs } = await openBrainstorm(repo);
  const storeOf = (planName: string) => `${basename(repo)}/${planName}`;
  const addPlan = async (planName: string, after: string[] = [], title = `feat: ${planName}`) => {
    await logs.specification.add({ plan_name: planName, title, after }, "user");
    return logs.plan.add({ plan_name: planName, approved: "yes" }, "user");
  };
  const addStartedPlan = async (planName: string, after: string[] = []) => {
    const plan = await addPlan(planName, after);
    await logs.plan.edit(plan.id, { factory_plans: [storeOf(planName)] }, "factory", plan.seq);
    await appendPlanEvent(storeOf(planName), { kind: "declared", repo, planName, branch: planName, worktree: repo, target: "main", brainstormRepo: repo, origin: null });
    return plan;
  };
  const landed = await addStartedPlan("base");
  await appendPlanEvent(storeOf("base"), { kind: "landed", target: "main", commit: git(repo, "rev-parse", "main") });
  const baseWave = crypto.randomUUID();
  await createWave(declaration(baseWave, { repo, plan: storeOf("base"), specifications: ["specification-1"], createdAt: "2026-01-01T00:00:00.000Z" }));
  await appendWaveEvent(baseWave, { kind: "stage", stage: "merged", reason: null });
  await addStartedPlan("engine", ["specification-1: it needs the base"]);
  await addPlan("view", ["specification-2"], "not conventional");
  await logs.plan.add({ plan_name: "empty", approved: "yes" }, "user");

  const answer = (await callAction("plans.get", { plan: storeOf("engine") })) as PlanAnswer;
  expect(answer.standing).toEqual({ state: "running", why: null, after: [{ id: landed.id, reason: "it needs the base", fulfilled: true }] });

  const unstarted = await failure(callAction("plans.get", { plan: storeOf("view") }));
  expect(unstarted.code).toBe("not_found");
  expect(unstarted.message).toContain("conventional");
  const refused = await failure(callAction("plans.get", { plan: storeOf("empty") }));
  expect(refused.message).toContain("has no specification");
});
