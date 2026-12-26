/**
 * What a planner run changed, told to the supervisors (`planner-report.ts`): batches written by `applyGraph` over draft
 * plans in the wave fixture's home. A stand-in listens on the tool server's socket, so a send starts no process.
 */
import { afterEach, expect } from "bun:test";
import { mkdirSync } from "node:fs";
import { createServer, type Server } from "node:net";
import { join } from "node:path";
import { toolServerPaths } from "../agents/tool-server.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { applyGraph, type GraphChange } from "../plan/graph-apply.ts";
import { readGraph } from "../plan/graph.ts";
import { addGoal, caseDir, useWaveFixture } from "../wave/wave-test-kit.ts";
import { readPlanMessages, type MessageSenderParty } from "./plan-messages.ts";
import { reportPlannerChanges } from "./planner-report.ts";

const test = useWaveFixture();

let toolServer: Server | undefined;
afterEach(() => void toolServer?.close());

async function world() {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const { dir, socket } = toolServerPaths();
  mkdirSync(dir, { recursive: true });
  toolServer = createServer().listen(socket);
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

test("each plan a run changed gets one message with its own changes, whatever plan cannot be told", async () => {
  const { repo, draft, goal, apply } = await world();
  const orphan = await draft("orphan", []);
  const [alpha, gamma] = [await draft("alpha"), await draft("gamma")];
  for (const name of ["beta", "quiet", "other"]) await draft(name);
  const upstream = await goal("beta");
  const linked = await goal("alpha");
  const moved = await goal("alpha", [upstream]);
  const changedBack = await goal("quiet");
  const unsupervised = await goal("orphan");
  const ofOtherRun = await goal("other");

  await apply("run-1", [link(unsupervised, upstream), link(linked, upstream, "uses its API"), unlink(moved, upstream), link(changedBack, upstream)]);
  await apply("run-2", [link(ofOtherRun, upstream)]);
  await apply("run-1", [{ op: "move", goal: moved, plan: gamma, reason: "built there" }, unlink(changedBack, upstream)]);
  const logged: string[] = [];
  await reportPlannerChanges(repo, "run-1", (text) => logged.push(text));

  const messages = await readPlanMessages(repo);
  const goals = [upstream, linked, moved, changedBack, unsupervised, ofOtherRun];
  const toldGoals = messages.map(({ to, from, text }) => [to, from, goals.filter((id) => text.includes(id))]);
  const from: MessageSenderParty = { kind: "planner", run: "run-1" };
  expect(toldGoals).toEqual([
    [{ kind: "plan", plan: alpha }, from, [upstream, linked, moved]],
    [{ kind: "plan", plan: gamma }, from, [upstream, moved]],
  ]);
  expect(messages[0]!.text).toContain("uses its API");
  expect(messages[1]!.text).toContain("built there");
  expect(logged).toHaveLength(1);
  expect(logged[0]).toContain(orphan);
});
