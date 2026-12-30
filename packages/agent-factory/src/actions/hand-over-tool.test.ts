/** The hand-over tools of the agent tool table as a planner's and a coder's thread call them, against stores of the case's own. */
import { beforeEach, expect, test } from "bun:test";
import { join } from "node:path";
import { CODER_DONE, PLANNER_DONE, WAVE_CHANGELOG, type AgentContract } from "agent-definitions/contracts";
import type { SessionId } from "harness-bridge";
import { obj, str } from "harness-bridge/schema";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { handOverRefusals, openHandOver, readHandOver } from "../agents/hand-over.ts";
import { writeThreadRecord } from "../agents/thread-launch.ts";
import type { ThreadRecord } from "../agents/tool-server.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { AGENT_TOOLS } from "./agent-tools.ts";

useCoreFixture();

const THREAD = "planner-thread" as SessionId;
const PLANNER_TOOL = AGENT_TOOLS.find(({ name }) => name === PLANNER_DONE.name)!;
const DONE = { summary: "one link less", proposals: ["drop beta"], goal_conflicts: [] };
const OTHER: AgentContract<{ text: string }> = { name: "other_done", description: "Another", schema: obj({ text: str({ description: "The text" }) }) };
/** The planner's contract as an older release had it. */
const OLDER: AgentContract<unknown> = {
  name: PLANNER_DONE.name,
  description: "The older one",
  schema: { ...PLANNER_DONE.schema, properties: { ...(PLANNER_DONE.schema.properties as object), retired: str({ description: "A field dropped since" }) } },
};

let repo: string;
let session: AgentSession;
let record: ThreadRecord;

beforeEach(async () => {
  repo = makeRepo();
  await openBrainstorm(repo);
  session = { dir: join(caseDir, "planner-session"), id: "run-1" };
  record = { role: "planner", systemPrompt: "", values: { [AGENT_VALUE.plannerRepo]: repo }, startedAt: 0, workspace: repo };
  await writeThreadRecord(THREAD, { ...record, session, contracts: [PLANNER_DONE] });
  await openHandOver(session, { contract: PLANNER_DONE, expect: "required" });
});

const call = (params: Record<string, unknown>) => PLANNER_TOOL.execute(params, { cwd: repo, sessionId: THREAD, signal: new AbortController().signal });
const read = () => readHandOver(session, PLANNER_DONE);
const conflictOf = (...goals: string[]) => ({ ...DONE, goal_conflicts: [{ goals, conflict: "they differ" }] });

test("a planner's call that names a specification of the brainstorm is stored", async () => {
  const { specification } = (await openBrainstorm(repo)).logs;
  const { id } = await specification.add({ plan_name: "alpha", title: "feat: a" }, "user");
  const done = conflictOf(id);

  expect((await call(done)).isError).toBe(false);
  expect(await read()).toMatchObject({ kind: "accepted", value: done });
});

test.each([
  { fault: "a wrong field", params: { ...DONE, proposals: "drop beta" }, place: "proposals", counted: { malformed: 1, refused: 0 } },
  { fault: "an unknown specification id", params: conflictOf("no-such-specification"), place: "goal_conflicts.0.goals.0: no-such-specification", counted: { malformed: 0, refused: 1 } },
])("a planner's call with $fault is refused with the place", async ({ params, place, counted }) => {
  expect(await call(params)).toMatchObject({ isError: true, text: expect.stringContaining(place) });
  expect((await read()).kind).toBe("refused");
  expect(await handOverRefusals(session)).toEqual(counted);
});

test.each([
  { expected: "none", turn: null, named: "expects no call" },
  { expected: "another contract", turn: { contract: OTHER, expect: "required" as const }, named: OTHER.name },
])("a call in a turn that expects $expected is refused with what the turn expects", async ({ turn, named }) => {
  await openHandOver(session, turn);
  expect(await call(DONE)).toMatchObject({ isError: true, text: expect.stringContaining(named) });
});

test("a thread is listed and checked with the contract of its start, also after a later run rewrote its record", async () => {
  await writeThreadRecord(THREAD, { ...record, session, contracts: [OLDER] });
  await writeThreadRecord(THREAD, record);

  expect(await PLANNER_TOOL.listingFor!("planner", THREAD)).toEqual({ description: OLDER.description, parameters: OLDER.schema });
  expect((await call({ ...DONE, other: "t" })).isError).toBe(true);
  expect((await call({ ...DONE, retired: "t" })).isError).toBe(false);
  expect(await read()).toEqual({ kind: "accepted", id: expect.any(String), value: DONE });
});

const CODER_TOOL = AGENT_TOOLS.find(({ name }) => name === CODER_DONE.name)!;
const GIVEN_IDS = ["f-1", "f-2"];
const REPORT = { done: "built", open_points: [] };
const fixed = (finding: string) => ({ finding, answer: "fixed", reason: "holds now" });

async function callCoderDone(params: Record<string, unknown>, isStopped = false) {
  const coderThread = "coder-thread" as SessionId;
  await writeThreadRecord(coderThread, { ...record, role: "coder", session, contracts: [CODER_DONE] });
  await openHandOver(session, { contract: CODER_DONE, expect: "required", given: { findings: GIVEN_IDS, isStopped } });
  return CODER_TOOL.execute(params, { cwd: repo, sessionId: coderThread, signal: new AbortController().signal });
}

test.each([
  { fault: "a finding id that was not given", params: { ...REPORT, findings: [fixed("f-3")] }, isStopped: false, named: "f-3 was not given; the valid ids are f-1, f-2" },
  { fault: "a finding named twice", params: { ...REPORT, findings: [fixed("f-1"), fixed("f-1")] }, isStopped: false, named: "findings.1.finding: f-1 is named twice" },
  { fault: "a stopped round without unfinished", params: REPORT, isStopped: true, named: "unfinished: required" },
])("coder_done with $fault is refused", async ({ params, isStopped, named }) => {
  expect(await callCoderDone(params, isStopped)).toMatchObject({ isError: true, text: expect.stringContaining(named) });
});

test("coder_done that leaves out a given id is accepted", async () => {
  const report = { ...REPORT, findings: [fixed("f-2")] };
  expect((await callCoderDone(report)).isError).toBe(false);
  expect(await readHandOver(session, CODER_DONE)).toMatchObject({ kind: "accepted", value: report });
});

test.each([
  { fault: "without a commit message", params: { entry: "- ENTRY" }, named: "commit: required" },
  { fault: "with bullets in its commit message", params: { entry: "- ENTRY", commit: { title: "feat: x", body: "- a bullet" } }, named: "commit.body" },
])("wave_changelog $fault is refused", async ({ params, named }) => {
  const tool = AGENT_TOOLS.find(({ name }) => name === WAVE_CHANGELOG.name)!;
  const orchestratorThread = "orchestrator-thread" as SessionId;
  await writeThreadRecord(orchestratorThread, { ...record, role: "orchestrator", session, contracts: [WAVE_CHANGELOG] });
  await openHandOver(session, { contract: WAVE_CHANGELOG, expect: "required" });
  const answer = await tool.execute(params, { cwd: repo, sessionId: orchestratorThread, signal: new AbortController().signal });
  expect(answer).toMatchObject({ isError: true, text: expect.stringContaining(named) });
});

test("a thread of a release before the contracts cannot call the tool", async () => {
  const olderThread = "older-thread" as SessionId;
  await writeThreadRecord(olderThread, record);
  const answer = await PLANNER_TOOL.execute(DONE, { cwd: repo, sessionId: olderThread, signal: new AbortController().signal });
  expect(answer).toMatchObject({ isError: true, text: expect.stringContaining("started without the tool") });
});
