/**
 * A planner run from `planner.start` to its recorded end (`planner.ts`, `planner-runner.ts`), its agent played in the
 * test process, its messages stored by a host opened there.
 */
import { afterEach, expect } from "bun:test";
import { randomUUID } from "node:crypto";
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { PlannerDone } from "agent-definitions/contracts";
import type { Engine, SessionId } from "harness-bridge";
import type { PostAddress } from "harness-bridge/message-pools";
import { recordSessionThread } from "../agents/agent-runs.ts";
import { pendingMessages, pointClientAt, postMessage } from "../agents/message-client.ts";
import { openMessageHost, type MessageHost } from "../agents/message-host.ts";
import { poolName, postAddress } from "../agents/messages.ts";
import { writeThreadRecord } from "../agents/thread-launch.ts";
import { readThreadRecord, toolServerPaths } from "../agents/tool-server.ts";
import { caseTests, noted } from "../base/base-test-kit.ts";
import { callAction } from "../core.ts";
import { caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import { addGoal } from "../wave/wave-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { openBrainstorm } from "./brainstorm.ts";
import { MESSAGE_KINDS } from "./message-kinds.ts";
import { appendPlannerEvent, plannersDir, type PlannerRun } from "./planner.ts";

useInProcessAgents();
const runners = useInProcessRunners();
useCoreFixture();
const test = caseTests();

const DONE: PlannerDone = { summary: "one link less", proposals: [], goal_conflicts: [] };
const SUPERVISOR = postAddress({ role: "supervisor", session: "session-of-alpha" });

let host: MessageHost | undefined;
afterEach(async () => {
  pointClientAt(null);
  await host?.close();
});

/** A repository with the draft plans alpha and beta of one goal each and the plan gamma of none. */
async function plannableRepo() {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const { dir } = toolServerPaths();
  mkdirSync(dir, { recursive: true });
  host = await openMessageHost({ kinds: MESSAGE_KINDS, engine: {} as Engine, stateDir: dir });
  pointClientAt(host);
  const repo = makeRepo();
  const { plan } = (await openBrainstorm(repo)).logs;
  const draft = async (planName: string) => {
    const { id } = await plan.add({ plan_name: planName, approved: "no" }, "user");
    // The log names a new record's sessions itself.
    await plan.edit(id, { sessions: [`session-of-${planName}`] }, "factory", (await plan.get(id))!.seq);
    return id;
  };
  const plans = { alpha: await draft("alpha"), beta: await draft("beta"), gamma: await draft("gamma") };
  const goals = { alpha: await addGoal(repo, "alpha"), beta: await addGoal(repo, "beta") };

  /** Starts a run and answers it once it ended. */
  const runToEnd = async (params: { plans?: string[]; request?: string } = {}): Promise<PlannerRun> => {
    const started = (await callAction("planner.start", { repo, ...params }, { origin: "starter" })).run;
    await runners.ended();
    const latest = (await callAction("planner.get", { repo })).run!;
    expect(latest.id).toBe(started.id);
    return latest;
  };
  return { repo, plans, goals, runToEnd };
}

/** The brief the prompt of the last played planner names. */
function lastBrief(): string {
  const { prompt } = noted<{ prompt: string }>("planning").at(-1)!;
  return readFileSync(/\S+brief\.md/.exec(prompt)![0], "utf8");
}

const waiting = async (post: PostAddress) => (await pendingMessages(post)).map(({ message }) => message);
const plannerPost = (repo: string) => postAddress({ role: "planner", repo });
const waitingTexts = async (repo: string) => (await waiting(plannerPost(repo))).map((message) => message.text);
const tellPlanner = (repo: string, text: string) =>
  postMessage({ kind: "message", pool: poolName({ kind: "repository", repo }), from: SUPERVISOR, to: plannerPost(repo), text });

test("a done run was briefed with the open graph, the asked goals and the waiting messages, which are taken then", async () => {
  const { repo, plans, goals, runToEnd } = await plannableRepo();
  await tellPlanner(repo, "keep my link");
  process.env.FAKE_PLANNER = JSON.stringify({ done: DONE });

  const run = await runToEnd({ plans: ["alpha", plans.gamma], request: "look at the parser" });

  expect(run).toMatchObject({ state: "done", result: DONE, error: null, origin: "starter", plans: [{ name: "alpha" }, { name: "gamma" }] });
  const brief = lastBrief();
  const { revision } = await callAction("graph.get", { repo });
  for (const part of [`revision ${revision}`, plans.beta, goals.beta, `## ${goals.alpha}: `, "keep my link", SUPERVISOR, plans.alpha, "look at the parser"]) expect(brief).toContain(part);
  // A goal of a plan not asked about stands in the graph alone.
  expect(brief).not.toContain(`## ${goals.beta}: `);
  expect(await waitingTexts(repo)).toEqual([]);
});

test("a run's summary, proposals and conflicts are those its agent handed over", async () => {
  const { goals, runToEnd } = await plannableRepo();
  const done: PlannerDone = { summary: "nothing to do", proposals: ["split alpha"], goal_conflicts: [{ goals: [goals.alpha, goals.beta], conflict: "both own the parser" }] };
  process.env.FAKE_PLANNER = JSON.stringify({ done });
  expect(await runToEnd()).toMatchObject({ state: "done", result: done });
});

for (const { fault, played, reason } of [
  { fault: "hands over nothing", played: {}, reason: "without planner_done" },
  { fault: "names an unknown goal in a conflict", played: { done: { ...DONE, goal_conflicts: [{ goals: ["no-such-goal"], conflict: "c" }] } }, reason: "no-such-goal is no specification" },
])
  test(`a run whose agent ${fault} is recorded failed with the reason`, async () => {
    const { runToEnd } = await plannableRepo();
    process.env.FAKE_PLANNER = JSON.stringify(played);
    expect(await runToEnd()).toMatchObject({ state: "failed", result: null, error: expect.stringContaining(reason) });
  });

test("the messages of a failed run come again with the next one, those of a done run do not", async () => {
  const { repo, runToEnd } = await plannableRepo();
  await tellPlanner(repo, "wait for me");

  process.env.FAKE_PLANNER = JSON.stringify({});
  expect((await runToEnd()).state).toBe("failed");
  process.env.FAKE_PLANNER = JSON.stringify({ done: DONE });
  await runToEnd();
  expect(lastBrief()).toContain("wait for me");
  await runToEnd();
  expect(lastBrief()).not.toContain("wait for me");
});

test("a message a done run read is confirmed by the next run when its runner died before it could", async () => {
  const { repo, runToEnd } = await plannableRepo();
  const { id } = await tellPlanner(repo, "read already");
  await appendPlannerEvent(repo, { kind: "run", id: "dead-run", plans: [], request: null, origin: null });
  await appendPlannerEvent(repo, { kind: "end", id: "dead-run", state: "done", result: DONE, messageIds: [id] });

  process.env.FAKE_PLANNER = JSON.stringify({ done: DONE });
  await runToEnd();

  expect(lastBrief()).not.toContain("read already");
  expect(await waitingTexts(repo)).toEqual([]);
});

test("a run that failed after changing a link still has the changed plan told", async () => {
  const { repo, goals, runToEnd } = await plannableRepo();
  process.env.FAKE_PLANNER = JSON.stringify({ changes: [{ op: "link", goal: goals.alpha, to: goals.beta, reason: "uses its API" }] });

  const run = await runToEnd();

  expect(run).toMatchObject({ state: "failed", error: expect.any(String), result: null });
  expect(await waiting(SUPERVISOR)).toMatchObject([{ from: plannerPost(repo), text: expect.stringContaining("uses its API") }]);
});

test("a run whose process died reads interrupted and the next one ends its thread and starts", async () => {
  const { repo, runToEnd } = await plannableRepo();
  await appendPlannerEvent(repo, { kind: "run", id: "dead-run", plans: [], request: null, origin: null });
  const leftThread = randomUUID() as SessionId;
  await recordSessionThread({ dir: join(plannersDir(), encodeURIComponent(repo), "dead-run"), id: "dead-run" }, leftThread);
  await writeThreadRecord(leftThread, { role: "planner", systemPrompt: "", values: {}, startedAt: 0, workspace: repo, factoryRoot: repo });
  expect((await callAction("planner.get", { repo })).run).toMatchObject({ id: "dead-run", state: "interrupted", endedAt: null });

  process.env.FAKE_PLANNER = JSON.stringify({ done: DONE });
  expect((await runToEnd()).state).toBe("done");
  expect(await readThreadRecord(leftThread)).toBeNull();
});
