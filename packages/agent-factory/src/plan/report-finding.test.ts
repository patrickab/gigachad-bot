/** Where the findings of the factory's agents say they come from, read from the repository's log of reported findings. */
import { beforeEach, expect, test } from "bun:test";
import { mkdir } from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import { readReportedFindings, type Finding } from "memory-store/exploration";
import { headCommit } from "memory-store/repo-map";
import { explainerJob } from "../agents/explainers.ts";
import { scoutDir, writeScoutDeclaration, type ScoutDeclaration } from "../agents/scouts.ts";
import { threadRecordPath, type ThreadRecord } from "../agents/tool-server.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { factoryHome } from "../base/home.ts";
import { lockFile } from "../base/lock.ts";
import { writeAtomic } from "../base/util.ts";
import { callAction } from "../core.ts";
import { fakeRecord, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { writeTask, type TaskRecord } from "../task/tasks.ts";
import { openBrainstorm } from "./brainstorm.ts";
import { createPlanStore } from "./plan-store.ts";
import { reportThreadFinding } from "./report-finding.ts";

useCoreFixture();

const SESSION = "thread-1";
const CHAT = "chat-1";
const WAVE = "wave-1";
const REPORT = { category: "performance", impact: "high", title: "The list is read twice", problem: "Opening it waits", evidence: [{ file: "a.txt", line: 1 }] };

let repo: string;
let plan: string;
beforeEach(async () => {
  repo = makeRepo();
  plan = (await createPlanStore(repo, "speed", repo, CHAT)).plan;
  // This process stands in for the explainer, which a stored report would start.
  await lockFile(explainerJob.files(join(factoryHome(), "explainers", basename(repo))).lock, "the explainer is busy");
});

/** The finding a thread of `role` with the agent values `values` reports, as the log holds it. */
async function reportedBy(role: string, values: Record<string, string>): Promise<Finding> {
  const record: ThreadRecord = { role, systemPrompt: "", values, startedAt: 0, workspace: repo };
  await mkdir(dirname(threadRecordPath(SESSION)), { recursive: true });
  await writeAtomic(threadRecordPath(SESSION), JSON.stringify(record));
  await reportThreadFinding(REPORT, SESSION, repo);
  const findings = await readReportedFindings(basename(repo));
  expect(findings).toHaveLength(1);
  return findings[0]!;
}

async function storedTask(fields: Partial<TaskRecord>): Promise<string> {
  const task = { ...fakeRecord(crypto.randomUUID(), repo), ...fields };
  await writeTask(task);
  return task.id;
}

/** The agent values of a scout sent by `caller`. */
async function scoutValues(caller: ScoutDeclaration["caller"]): Promise<Record<string, string>> {
  const id = crypto.randomUUID();
  const dir = scoutDir(caller, id);
  const agent = { tier: "mini", model: "a/b", thinking: null } as const;
  await writeScoutDeclaration(dir, { id, role: "scout", answerContract: null, caller, repo, cwd: repo, concern: "c", params: { length: "brief" }, mapStore: basename(repo), plan, commit: "abc", agent, createdAt: new Date().toISOString() });
  return { [AGENT_VALUE.scoutId]: id, [AGENT_VALUE.scoutDir]: dir };
}

test.each<[string, string, () => Promise<{ values: Record<string, string>; task: string; wave: string }>]>([
  ["a coder's", "coder", async () => {
    const task = await storedTask({ wave: WAVE, plan });
    return { values: { [AGENT_VALUE.taskId]: task }, task, wave: WAVE };
  }],
  ["a task reviewer's", "reviewer", async () => ({ values: { [AGENT_VALUE.reviewWave]: WAVE, [AGENT_VALUE.reviewTask]: "task-1", [AGENT_VALUE.reviewPlan]: plan }, task: "task-1", wave: WAVE })],
  ["an orchestrator's", "orchestrator", async () => ({ values: { [AGENT_VALUE.orchestratorWave]: WAVE, [AGENT_VALUE.orchestratorPlan]: plan }, task: "", wave: WAVE })],
  ["an architect's", "architect", async () => ({ values: { [AGENT_VALUE.architectPlan]: plan }, task: "", wave: "" })],
  ["a coder's scout's", "scout", async () => {
    const task = await storedTask({ wave: WAVE, plan });
    return { values: await scoutValues({ kind: "task", id: task }), task, wave: WAVE };
  }],
  ["a wave's scout's", "scout", async () => ({ values: await scoutValues({ kind: "wave", id: WAVE }), task: "", wave: WAVE })],
])("%s finding carries its session, work, commit and the chat of its plan", async (_name, role, agent) => {
  const { values, task, wave } = await agent();

  expect(await reportedBy(role, values)).toMatchObject({ session: SESSION, by: role, task, wave, plan, chat: CHAT, commit: await headCommit(repo) });
});

test("a stored report wakes the explainer of its repository", async () => {
  await reportedBy("reviewer", {});

  // Without `repo` it answers for the repositories woken before.
  expect(await callAction("explainers.wake", {})).toMatchObject({ explainers: [{ repo, waiting: 1 }] });
});

test("a plan started by no chat names the first session of its plan record", async () => {
  const { plan: store } = await createPlanStore(repo, "later", repo, undefined);
  await (await openBrainstorm(repo, "chat-2")).logs.plan.add({ plan_name: "later", approved: "no" }, "user");

  expect(await reportedBy("architect", { [AGENT_VALUE.architectPlan]: store })).toMatchObject({ plan: store, chat: "chat-2" });
});

test.each<[string, string, () => Promise<Record<string, string>>]>([
  ["a task outside a wave", "coder", async () => ({ [AGENT_VALUE.taskId]: await storedTask({}) })],
  ["a workspace's reviewer", "reviewer", async () => ({ [AGENT_VALUE.reviewWorkspace]: join(repo, "workspace") })],
])("%s stores its finding without a plan", async (_name, role, values) => {
  expect(await reportedBy(role, await values())).toMatchObject({ session: SESSION, wave: "", plan: "", chat: "" });
});
