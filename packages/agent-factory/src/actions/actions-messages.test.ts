/**
 * `messages.send` and `messages.list` (`actions-messages.ts`): who a message is from and whose list shows it. A
 * supervisor calls with its session, an architect with its agent values; a stand-in listens on the tool server's
 * socket, so a send starts no process. The agent's text of a list is its view (`factory-tool.ts`).
 */
import { afterEach, expect } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { createServer, type Server } from "node:net";
import { basename, join } from "node:path";
import { toolServerPaths } from "../agents/tool-server.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { caseTests, restoreEnv } from "../base/base-test-kit.ts";
import { ASSIGNMENT_ENV } from "../base/thread-record.ts";
import { callAction } from "../core.ts";
import type { PlanMessage } from "../notify/plan-messages.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { caseDir, useCoreFixture } from "../task/core-test-kit.ts";
import { registeredRepo } from "./actions-test-kit.ts";
import { actionView } from "./factory-tool.ts";

useCoreFixture();
const test = caseTests();

const savedEnv = { ...process.env };
let toolServer: Server | undefined;
afterEach(() => {
  toolServer?.close();
  restoreEnv(savedEnv);
});

test("the agent reads a listed message's text verbatim: API routes, paths and ids stay", () => {
  const text = "Agree on GET /api/factory/plans and /home/noob/repo/db/schema/12.sql for task 13624649-1111-4222-8333-444455556666";
  const message: PlanMessage = { id: "5f0c2a9e-1111-4222-8333-444455556666", at: "2026-01-01T00:00:00.000Z", from: { kind: "planner", run: "r1" }, to: { kind: "planner" }, text, deliveredAt: null };

  const view = actionView("messages.list", {}, { messages: [message] }).text;
  expect(view).toContain(text);
  expect(view).toContain(`message ${message.id}`);
});

test("a supervisor's and an architect's message carry their sender, and each caller lists only its own, newest first", async () => {
  const { dir, socket } = toolServerPaths();
  mkdirSync(dir, { recursive: true });
  toolServer = createServer().listen(socket);
  const repo = await registeredRepo();
  const { logs } = await openBrainstorm(repo);
  const addPlan = async (planName: string, session: string) => {
    const plan = await logs.plan.add({ plan_name: planName, approved: "no" }, "user");
    await logs.plan.edit(plan.id, { sessions: [session] }, "factory", plan.seq);
    return plan.id;
  };
  const engine = await addPlan("engine", "session-a");
  const view = await addPlan("view", "session-b");
  const docs = await addPlan("docs", "session-c");
  const store = `${basename(repo)}/view`;
  await appendPlanEvent(store, { kind: "declared", repo, planName: "view", branch: "view", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
  const assignment = join(caseDir, "architect.json");
  writeFileSync(assignment, JSON.stringify({ values: { [AGENT_VALUE.architectPlan]: store } }));

  const send = (to: string, text: string, origin: string) => callAction("messages.send", { repo, to, text }, { origin });
  const list = async (origin: string) => ((await callAction("messages.list", { repo }, { origin })) as { messages: PlanMessage[] }).messages;
  const texts = (messages: PlanMessage[]) => messages.map((message) => message.text);

  await send("view", "from the engine's supervisor", "session-a");
  process.env[ASSIGNMENT_ENV] = assignment;
  await send("engine", "from the view's architect", "architect-session");
  const architectList = await list("architect-session");
  delete process.env[ASSIGNMENT_ENV];
  await send("planner", "from the docs' supervisor", "session-c");

  expect(architectList.map(({ text, from }) => [text, from])).toEqual([["from the view's architect", { kind: "architect", plan: view }]]);
  const engineList = await list("session-a");
  expect(texts(engineList)).toEqual(["from the view's architect", "from the engine's supervisor"]);
  expect(engineList[1]).toMatchObject({ from: { kind: "supervisor", session: "session-a", plan: engine }, to: { kind: "plan", plan: view } });
  expect(texts(await list("session-b"))).toEqual(["from the engine's supervisor"]);
  expect((await list("session-c")).map(({ from }) => from)).toEqual([{ kind: "supervisor", session: "session-c", plan: docs }]);
});
