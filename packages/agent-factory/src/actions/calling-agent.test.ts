/**
 * Who a graph action's caller is (`calling-agent.ts`): the agent values each role runs with, written to an
 * assignment file, over a plan built in another repository than its brainstorm's.
 */
import { afterEach, expect } from "bun:test";
import { writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { caseTests, failure, restoreEnv } from "../base/base-test-kit.ts";
import { ASSIGNMENT_ENV } from "../base/thread-record.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import type { GraphAuthor } from "../plan/graph-apply.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { registeredRepo } from "./actions-test-kit.ts";
import { brainstormRepoOfCall, callingAgent } from "./calling-agent.ts";

useCoreFixture();
const test = caseTests();

const savedEnv = { ...process.env };
afterEach(() => restoreEnv(savedEnv));

/** A brainstorm in `repo` with one plan that is built in `codeRepo`. */
async function world() {
  const repo = await registeredRepo();
  const codeRepo = makeRepo(true, "code");
  const { logs } = await openBrainstorm(repo);
  const plan = (await logs.plan.add({ plan_name: "view", approved: "no" }, "user")).id;
  const store = `${basename(codeRepo)}/view`;
  await appendPlanEvent(store, { kind: "declared", repo: codeRepo, planName: "view", branch: "view", worktree: codeRepo, target: "main", brainstormRepo: repo, origin: null });
  return { repo, codeRepo, plan, store };
}

function runAs(values: Record<string, string>): void {
  const assignment = join(caseDir, "assignment.json");
  writeFileSync(assignment, JSON.stringify({ values }));
  process.env[ASSIGNMENT_ENV] = assignment;
}

const context = (cwd: string, origin?: string) => ({ cwd, origin, signal: undefined, env: undefined, sender: "supervisor" as const });

test("each role is its own author in the brainstorm's repository, from the folder of another one too", async () => {
  const { repo, codeRepo, plan, store } = await world();
  const inCodeRepo = context(codeRepo, "session-a");
  const agents: { values: Record<string, string>; author: GraphAuthor }[] = [
    { values: { [AGENT_VALUE.agentRole]: "architect", [AGENT_VALUE.architectPlan]: store, [AGENT_VALUE.architectRun]: "turn-1" }, author: { role: "architect", plan, run: "turn-1" } },
    // Its calls run with its supervisor's origin, which must not make it the supervisor.
    { values: { [AGENT_VALUE.agentRole]: "orchestrator", [AGENT_VALUE.orchestratorPlan]: store, [AGENT_VALUE.orchestratorWave]: "wave-1" }, author: { role: "orchestrator", wave: "wave-1" } },
    { values: { [AGENT_VALUE.agentRole]: "planner", [AGENT_VALUE.plannerRun]: "run-1", [AGENT_VALUE.plannerRepo]: repo }, author: { role: "planner", run: "run-1" } },
  ];

  expect(await callingAgent(undefined, context(repo, "session-a"))).toEqual({ repo, author: { role: "supervisor", session: "session-a" } });
  for (const { values, author } of agents) {
    runAs(values);
    expect(await callingAgent(undefined, inCodeRepo)).toEqual({ repo, author });
    expect(await brainstormRepoOfCall(repo, inCodeRepo)).toBe(repo);
  }
});

test("an agent that names another repository and any other role are refused", async () => {
  const { codeRepo, store } = await world();

  runAs({ [AGENT_VALUE.agentRole]: "architect", [AGENT_VALUE.architectPlan]: store, [AGENT_VALUE.architectRun]: "turn-1" });
  expect(await failure(callingAgent(codeRepo, context(codeRepo)))).toMatchObject({ code: "refused" });
  expect(await failure(brainstormRepoOfCall(codeRepo, context(codeRepo)))).toMatchObject({ code: "refused" });
  runAs({ [AGENT_VALUE.agentRole]: "coder" });
  expect(await failure(callingAgent(undefined, context(codeRepo, "session-a")))).toMatchObject({ code: "refused" });
});
