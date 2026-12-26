/**
 * A planner run from `planner.start` to its recorded end (`planner.ts`, `planner-runner.ts`), its agent played in the
 * test process. A stand-in listens on the tool server's socket, so a sent message starts no process.
 */
import { afterEach, expect } from "bun:test";
import { randomUUID } from "node:crypto";
import { mkdirSync, readFileSync } from "node:fs";
import { createServer, type Server } from "node:net";
import { join } from "node:path";
import type { SessionId } from "harness-bridge";
import { recordSessionThread } from "../agents/agent-runs.ts";
import { writeThreadRecord } from "../agents/thread-launch.ts";
import { readThreadRecord, toolServerPaths } from "../agents/tool-server.ts";
import { caseTests, noted } from "../base/base-test-kit.ts";
import { callAction } from "../core.ts";
import { plannerInbox, readPlanMessages, sendPlanMessage } from "../notify/plan-messages.ts";
import { caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import { addGoal } from "../wave/wave-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { openBrainstorm } from "./brainstorm.ts";
import { appendPlannerEvent, plannersDir, type PlannerDone, type PlannerRun } from "./planner.ts";

useInProcessAgents();
const runners = useInProcessRunners();
useCoreFixture();
const test = caseTests();

const DONE: PlannerDone = { summary: "one link less", proposals: [], goal_conflicts: [] };
const SUPERVISOR = { kind: "supervisor", session: "session-of-alpha", plan: null } as const;

let toolServer: Server | undefined;
afterEach(() => void toolServer?.close());

/** A repository with the draft plans alpha and beta of one goal each and the plan gamma of none. */
async function plannableRepo() {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const { dir, socket } = toolServerPaths();
  mkdirSync(dir, { recursive: true });
  toolServer = createServer().listen(socket);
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

const waitingTexts = async (repo: string) => (await plannerInbox(repo)).map((message) => message.text);

test("a done run was briefed with the open graph, the asked goals and the waiting messages, which are taken then", async () => {
  const { repo, plans, goals, runToEnd } = await plannableRepo();
  await sendPlanMessage({ repo, from: { ...SUPERVISOR, plan: plans.alpha }, to: { kind: "planner" }, text: "keep my link" });
  process.env.FAKE_PLANNER = JSON.stringify({ done: DONE });

  const run = await runToEnd({ plans: ["alpha", plans.gamma], request: "look at the parser" });

  expect(run).toMatchObject({ state: "done", result: DONE, error: null, origin: "starter", plans: [{ name: "alpha" }, { name: "gamma" }] });
  const brief = lastBrief();
  const { revision } = await callAction("graph.get", { repo });
  for (const part of [`revision ${revision}`, plans.beta, goals.beta, `## ${goals.alpha}: `, "keep my link", plans.alpha, "look at the parser"]) expect(brief).toContain(part);
  // A goal of a plan not asked about stands in the graph alone.
  expect(brief).not.toContain(`## ${goals.beta}: `);
  expect(await waitingTexts(repo)).toEqual([]);
});

test("a run that failed after changing a link still has the changed plan told and leaves the messages waiting", async () => {
  const { repo, plans, goals, runToEnd } = await plannableRepo();
  await sendPlanMessage({ repo, from: SUPERVISOR, to: { kind: "planner" }, text: "wait for me" });
  process.env.FAKE_PLANNER = JSON.stringify({ changes: [{ op: "link", goal: goals.alpha, to: goals.beta, reason: "uses its API" }] });

  const run = await runToEnd();

  expect(run).toMatchObject({ state: "failed", error: expect.any(String), result: null });
  const told = (await readPlanMessages(repo)).filter(({ from }) => from.kind === "planner");
  expect(told).toMatchObject([{ from: { run: run.id }, to: { kind: "plan", plan: plans.alpha }, text: expect.stringContaining("uses its API") }]);
  expect(await waitingTexts(repo)).toEqual(["wait for me"]);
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
