/** The hand-over tools of the agent tool table as an architect's and a coder's thread call them, against stores of the case's own. */
import { beforeEach, expect, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { ARCHITECT_DONE, CODER_DONE, WAVE_CHANGELOG, type AgentContract, type ArchitectDone } from "agent-definitions/contracts";
import type { SessionId } from "harness-bridge";
import { obj, str } from "harness-bridge/schema";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { handOverRefusals, openHandOver, readHandOver } from "../agents/hand-over.ts";
import { writeThreadRecord } from "../agents/thread-launch.ts";
import type { ThreadRecord } from "../agents/tool-server.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { git } from "../base/base-test-kit.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { AGENT_TOOLS } from "./agent-tools.ts";

useCoreFixture();

const THREAD = "architect-thread" as SessionId;
const ARCHITECT_TOOL = AGENT_TOOLS.find(({ name }) => name === ARCHITECT_DONE.name)!;
const DONE: ArchitectDone = { decisions: [{ decision: "one link less", reason: "nothing needs it" }], specifications: [], commit: { title: "feat: x", body: "The app lacked x. It has it now." }, proposals: ["drop beta"] };
const OTHER: AgentContract<{ text: string }> = { name: "other_done", description: "Another", schema: obj({ text: str({ description: "The text" }) }) };
/** The architect's contract as an older release had it. */
const OLDER: AgentContract<unknown> = {
  name: ARCHITECT_DONE.name,
  description: "The older one",
  schema: { ...ARCHITECT_DONE.schema, properties: { ...(ARCHITECT_DONE.schema.properties as object), retired: str({ description: "A field dropped since" }) } },
};

let repo: string;
let session: AgentSession;
let record: ThreadRecord;

beforeEach(async () => {
  repo = makeRepo();
  session = { dir: join(caseDir, "architect-session"), id: "run-1" };
  record = { role: "architect", systemPrompt: "", values: { [AGENT_VALUE.architectPlan]: "app/plan" }, startedAt: 0, workspace: repo };
  await writeThreadRecord(THREAD, { ...record, session, contracts: [ARCHITECT_DONE] });
  await openHandOver(session, { contract: ARCHITECT_DONE, expect: "required" });
});

const call = (params: Record<string, unknown>) => ARCHITECT_TOOL.execute(params, { cwd: repo, sessionId: THREAD, signal: new AbortController().signal });
const read = () => readHandOver(session, ARCHITECT_DONE);
const consuming = (contract: string) => ({ ...DONE, specifications: [{ specification: "specification-1", provides: [], consumes: [contract] }] });

test("an architect's call that passes the check is stored", async () => {
  expect((await call(DONE)).isError).toBe(false);
  expect(await read()).toMatchObject({ kind: "accepted", value: DONE });
});

/** A plan store whose central branch holds `a.txt` and, unlike the checkout, `central.txt`. */
async function declarePlanStore(store: string): Promise<void> {
  git(repo, "switch", "--quiet", "-c", "central");
  writeFileSync(join(repo, "central.txt"), "central\n");
  git(repo, "add", "central.txt");
  git(repo, "commit", "--quiet", "-m", "central");
  git(repo, "switch", "--quiet", "-");
  await appendPlanEvent(store, { kind: "declared", repo, planName: "plan", branch: "central", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
}

const reading = (...paths: string[]) => ({ ...DONE, specifications: [{ specification: "specification-1", provides: [], consumes: [], reads: paths.map((path) => ({ path })) }] });

test("an architect's call is stored and names the paths of reads the plan's central branch lacks", async () => {
  await declarePlanStore("app/plan");
  const answer = await call(reading("a.txt", "central.txt", "later/"));
  expect(answer).toMatchObject({ isError: false, text: expect.stringContaining("count as new: later/") });
  expect(await read()).toMatchObject({ kind: "accepted", value: reading("a.txt", "central.txt", "later/") });
});

test.each([
  { fault: "a repeated path of reads", params: reading("a.txt", "a.txt"), place: "specifications[0].reads[1].path repeats a.txt", counted: { malformed: 0, refused: 1 } },
  { fault: "a wrong field", params: { ...DONE, proposals: "drop beta" }, place: "proposals", counted: { malformed: 1, refused: 0 } },
  { fault: "an unknown contract", params: consuming("no-such-contract"), place: "no-such-contract", counted: { malformed: 0, refused: 1 } },
])("an architect's call with $fault is refused with the place", async ({ params, place, counted }) => {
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

  expect(await ARCHITECT_TOOL.listingFor!("architect", THREAD)).toEqual({ description: OLDER.description, parameters: OLDER.schema });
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
  const answer = await ARCHITECT_TOOL.execute(DONE, { cwd: repo, sessionId: olderThread, signal: new AbortController().signal });
  expect(answer).toMatchObject({ isError: true, text: expect.stringContaining("started without the tool") });
});
