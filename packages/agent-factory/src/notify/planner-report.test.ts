/**
 * What a planner run changed, told to the supervisors (`planner-report.ts`): batches written by `applyGraph` over draft
 * plans in the wave fixture's home. The messages are stored by a host opened in the test process.
 */
import { afterEach, expect } from "bun:test";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import type { Engine } from "harness-bridge";
import { pendingMessages, pointClientAt } from "../agents/message-client.ts";
import { openMessageHost, type MessageHost } from "../agents/message-host.ts";
import { poolName, postAddress } from "../agents/messages.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { applyGraph, type GraphChange } from "../plan/graph-apply.ts";
import { readGraph } from "../plan/graph.ts";
import { MESSAGE_KINDS } from "../plan/message-kinds.ts";
import { addGoal, caseDir, useWaveFixture } from "../wave/wave-test-kit.ts";
import { reportPlannerChanges } from "./planner-report.ts";

const test = useWaveFixture();

let host: MessageHost | undefined;
afterEach(async () => {
  pointClientAt(null);
  await host?.close();
});

async function world() {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const { dir } = toolServerPaths();
  mkdirSync(dir, { recursive: true });
  host = await openMessageHost({ kinds: MESSAGE_KINDS, engine: {} as Engine, stateDir: dir });
  pointClientAt(host);
  const repo = join(caseDir, "repo");
  mkdirSync(repo);
  const brainstorm = await openBrainstorm(repo);
  const { plan } = brainstorm.logs;

  const draft = async (planName: string, sessions = [`session-of-${planName}`]) => {
    const { id } = await plan.add({ plan_name: planName, approved: "no" }, "user");
    // The log names a new record's sessions itself: the case's own are written afterwards.
    await plan.edit(id, { sessions }, "factory", (await plan.get(id))!.seq);
    return id;
  };
  const goal = (planName: string, after: string[] = []) => addGoal(repo, planName, after);
  const apply = async (run: string, changes: GraphChange[]) =>
    applyGraph(repo, { revision: (await readGraph(brainstorm)).revision, changes }, { role: "planner", run }, {});
  return { repo, draft, goal, apply };
}

const link = (goal: string, to: string, reason = "needs it"): GraphChange => ({ op: "link", goal, to, reason });
const unlink = (goal: string, to: string, reason = "no longer needs it"): GraphChange => ({ op: "unlink", goal, to, reason });

const told = async (session: string) => (await pendingMessages(postAddress({ role: "supervisor", session }))).map(({ message }) => message);

test("each changed plan's supervising session is told once, one message for several plans of one supervisor", async () => {
  const { repo, draft, goal, apply } = await world();
  const orphan = await draft("orphan", []);
  await draft("alpha", ["session-of-both"]);
  const gamma = await draft("gamma", ["session-of-both"]);
  for (const name of ["delta", "beta", "quiet", "other"]) await draft(name);
  const upstream = await goal("beta");
  const ofDelta = await goal("delta");
  const linked = await goal("alpha");
  const moved = await goal("alpha", [upstream]);
  const changedBack = await goal("quiet");
  const unsupervised = await goal("orphan");
  const ofOtherRun = await goal("other");

  await apply("run-1", [link(unsupervised, upstream), link(linked, upstream, "uses its API"), unlink(moved, upstream), link(changedBack, upstream)]);
  await apply("run-1", [link(ofDelta, upstream)]);
  await apply("run-2", [link(ofOtherRun, upstream)]);
  await apply("run-1", [{ op: "move", goal: moved, plan: gamma, reason: "built there" }, unlink(changedBack, upstream)]);
  const logged: string[] = [];
  await reportPlannerChanges(repo, "run-1", (text) => logged.push(text));
  await reportPlannerChanges(repo, "run-1", () => {});

  const goals = [upstream, ofDelta, linked, moved, changedBack, unsupervised, ofOtherRun];
  const toldGoals = async (session: string) => (await told(session)).map(({ text }) => goals.filter((id) => text.includes(id)));
  expect(await toldGoals("session-of-both")).toEqual([[upstream, linked, moved]]);
  expect(await toldGoals("session-of-delta")).toEqual([[upstream, ofDelta]]);
  expect(await toldGoals("session-of-quiet")).toEqual([]);
  expect(await toldGoals("session-of-other")).toEqual([]);

  const [message] = await told("session-of-both");
  expect(message).toMatchObject({ pool: poolName({ kind: "repository", repo }), from: postAddress({ role: "planner", repo }) });
  for (const part of ["uses its API", "built there", "Plan alpha", "Plan gamma"]) expect(message!.text).toContain(part);
  expect(logged).toHaveLength(1);
  expect(logged[0]).toContain("orphan");
});
