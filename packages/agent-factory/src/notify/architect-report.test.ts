/**
 * What an architect's turn changed in other plans, told to their supervisors (`architect-report.ts`): batches written by
 * `applyGraph` over draft plans in the wave fixture's home. The messages are stored by a host opened in the test process.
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
import { applyGraph, type GraphAuthor, type GraphChange } from "../plan/graph-apply.ts";
import { readGraph } from "../plan/graph.ts";
import { MESSAGE_KINDS } from "../plan/message-kinds.ts";
import { addGoal, caseDir, useWaveFixture } from "../wave/wave-test-kit.ts";
import { reportArchitectChanges } from "./architect-report.ts";

const test = useWaveFixture();

const supervisor = (session: string) => postAddress({ role: "supervisor", session });

let host: MessageHost | undefined;
afterEach(async () => {
  pointClientAt(null);
  await host?.close();
});

/** A brainstorm whose plan `own` is the one of the architect. */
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
  const own = await draft("own");
  const applyAs = async (author: GraphAuthor, changes: GraphChange[]) => applyGraph(repo, { revision: (await readGraph(brainstorm)).revision, changes }, author, {});
  const apply = (run: string, changes: GraphChange[]) => applyAs({ role: "architect", plan: own, run }, changes);
  /** Reports the turn; answers what it logged. */
  const report = async (turn: string) => {
    const logged: string[] = [];
    await reportArchitectChanges({ repo, plan: own, turn }, (text) => logged.push(text));
    return logged;
  };
  return { repo, draft, goal, applyAs, apply, report };
}

const link = (goal: string, to: string, reason = "needs it"): GraphChange => ({ op: "link", goal, to, reason });
const unlink = (goal: string, to: string, reason = "no longer needs it"): GraphChange => ({ op: "unlink", goal, to, reason });

const told = async (session: string) => (await pendingMessages(supervisor(session))).map(({ message }) => message);

test("each other changed plan's supervising session is told the turn's net changes once, one message for several plans of one supervisor", async () => {
  const { repo, draft, goal, applyAs, apply, report } = await world();
  await draft("orphan", []);
  for (const name of ["alpha", "gamma"]) await draft(name, ["session-of-both"]);
  for (const name of ["delta", "quiet", "other"]) await draft(name);
  const upstream = await goal("own");
  const ofDelta = await goal("delta");
  const linked = await goal("alpha");
  const unlinked = await goal("gamma", [upstream]);
  const changedBack = await goal("quiet");
  const unsupervised = await goal("orphan");
  const ofOthers = await goal("other");

  await apply("turn-1", [link(unsupervised, upstream), link(linked, upstream, "uses its API"), link(changedBack, upstream)]);
  await apply("turn-1", [link(ofDelta, upstream)]);
  await apply("turn-2", [link(ofOthers, upstream)]);
  await applyAs({ role: "supervisor", session: "session-of-other" }, [unlink(ofOthers, upstream)]);
  await apply("turn-1", [unlink(unlinked, upstream, "agreed as a contract"), unlink(changedBack, upstream)]);
  const logged = await report("turn-1");
  await report("turn-1");

  const goals = [upstream, ofDelta, linked, unlinked, changedBack, unsupervised, ofOthers];
  const toldGoals = async (session: string) => (await told(session)).map(({ text }) => goals.filter((id) => text.includes(id)));
  expect(await toldGoals("session-of-both")).toEqual([[upstream, linked, unlinked]]);
  expect(await toldGoals("session-of-delta")).toEqual([[upstream, ofDelta]]);
  expect(await toldGoals("session-of-quiet")).toEqual([]);
  expect(await toldGoals("session-of-other")).toEqual([]);

  const [message] = await told("session-of-both");
  expect(message).toMatchObject({ pool: poolName({ kind: "repository", repo }), from: supervisor("session-of-own") });
  for (const part of ["uses its API", "agreed as a contract", "Plan alpha", "Plan gamma"]) expect(message!.text).toContain(part);
  expect(logged).toHaveLength(1);
  expect(logged[0]).toContain("orphan");
});

test("changes of the architect's own plan are told to nobody, those of another plan also to a session that supervises both", async () => {
  const { draft, goal, apply, report } = await world();
  await draft("sibling", ["session-of-own"]);
  const [ofOwn, upstream] = [await goal("own"), await goal("own")];
  const ofSibling = await goal("sibling");

  await apply("turn-1", [link(ofOwn, upstream)]);
  await report("turn-1");
  expect(await told("session-of-own")).toEqual([]);

  await apply("turn-2", [unlink(ofOwn, upstream), link(ofSibling, upstream)]);
  await report("turn-2");
  const [message, ...others] = await told("session-of-own");
  expect(others).toEqual([]);
  expect(message!.text).toContain(ofSibling);
  expect(message!.text).not.toContain(ofOwn);
});
