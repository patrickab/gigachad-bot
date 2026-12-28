/**
 * The `spawn_subagent` tool on the real core, a real scout a thread of the fake Pi engine: a report reaches a coder or
 * a supervisor exactly once, and a stopped wait leaves no process behind. One test runs a scout and every CLI child; the
 * others start idle scouts from this process (`startInProcess`) and end them themselves, and all but the stopped wait
 * also read them here (`answerInProcess`).
 *
 * - Its own time limit: a test starts one CLI child after another and exceeds the suite's 30 s on a loaded machine. Bun
 *   then kills the running child, which fails as `the factory CLI exited 143` between tests
 */
import { afterEach, beforeEach, describe, expect, setDefaultTimeout, spyOn, test } from "bun:test";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { callAction } from "../core.ts";
import { until } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { readDelivered } from "../notify/notified.ts";
import { scoutNoticeKey } from "../notify/notify.ts";
import { namespaceNotices } from "../actions/namespaces.ts";
import { callInProcess, runToolCallsInProcess } from "../actions/actions-test-kit.ts";
import { reportScout, startIdleScouts } from "../agents/scout-test-kit.ts";
import { scoutDirOf, scoutDirs, type ScoutView } from "../agents/scouts.ts";
import { createScoutTracker, scoutEnded } from "../actions/spawn-subagent-tool.ts";
import { registerSpawnSubagentTool } from "./spawn-subagent-tool.ts";
import { useFakePiModels, useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import { callServerTool, fakePiPrompt } from "../../../harness-bridge/test/support/fakePi.ts";
import * as cliCalls from "../actions/factory-call.ts";

const TEST_TIMEOUT_MS = 120_000;
setDefaultTimeout(TEST_TIMEOUT_MS);
const agents = useInProcessAgents();
const REPORT = "RESULT\nthe answer\n\nKEY FACTS\n- a.txt:1 holds a";
useCoreFixture();

let ctx: ExtensionContext;

beforeEach(() => {
  Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
  ctx = { cwd: makeRepo(), sessionManager: { getSessionId: () => "supervisor-session" } } as unknown as ExtensionContext;
});

const undos: (() => void)[] = [];
afterEach(() => {
  for (const undo of undos.splice(0)) undo();
});

/** Scouts started from here on start in this process and are idle until `reportScout`; what waits for them is still a CLI child. */
function startInProcess(): void {
  undos.push(startIdleScouts(), runToolCallsInProcess());
}

/** `startInProcess`, with every other call of the CLI child answered by this process's core too. */
function answerInProcess(): void {
  startInProcess();
  const actionCall = spyOn(cliCalls, "factoryCall").mockImplementation(callInProcess);
  undos.push(() => actionCall.mockRestore());
}

const scoutNow = async (id: string) => ((await callAction("scouts.get", { id })) as { scout: ScoutView }).scout;

/** The pids of this process's children that wait for a scout. */
const waitingProcesses = () => Bun.spawnSync(["pgrep", "-P", String(process.pid), "-f", "scouts.get"]).stdout.toString().split("\n").filter(Boolean);

describe("a coder's scouts", () => {
  test("a held turn end that is stopped while a scout runs ends and leaves no waiting process", async () => {
    startInProcess();
    const tracker = createScoutTracker({ isCoder: () => true });
    const { result } = await tracker.call({ type: "scout", task: "how a works", params: { writes: ["map/a/b"] } }, undefined, ctx);
    let isStopped = false;
    const held = tracker.held(() => isStopped);
    await until(() => waitingProcesses().length > 0);
    isStopped = true;
    expect(await held).toEqual([]);
    expect(waitingProcesses()).toEqual([]);
    expect(scoutEnded(await scoutNow(result.scout.id))).toBe(false);
  });

  test("a report arrives once: held until the turn end, or answered by a wait and not repeated", async () => {
    answerInProcess();
    const tracker = createScoutTracker({ isCoder: () => true });
    const { result } = await tracker.call({ type: "scout", task: "how a works", params: { writes: ["map/a/b"] } }, undefined, ctx);
    const held = tracker.held(() => false);
    await reportScout(await scoutDirOf(result.scout.id), REPORT);
    const reports = await held;
    expect(reports.map((report) => report.details.scout)).toEqual([result.scout.id]);
    expect(reports[0].content).toContain("KEY FACTS");
    expect(await tracker.held(() => false)).toEqual([]);
    const waitedCall = tracker.call({ type: "scout", task: "how a works", params: { writes: ["map/a/b"], wait: true } }, undefined, ctx);
    const secondScout = async () => (await scoutDirs()).find((dir) => !dir.endsWith(result.scout.id));
    await until(async () => (await secondScout()) !== undefined);
    await reportScout((await secondScout())!, REPORT);
    const waited = await waitedCall;
    expect(waited.result).toMatchObject({ timedOut: false, scout: { state: "done" } });
    expect(await tracker.held(() => false)).toEqual([]);
  });
});

describe("a supervisor's scouts", () => {
  test("wait: false answers at once and owes the coder path nothing: the factory report delivers it", async () => {
    answerInProcess();
    const tracker = createScoutTracker({ isCoder: () => false });
    const { result } = await tracker.call({ type: "scout", task: "how a works", params: { writes: ["map/a/b"] } }, undefined, ctx);
    expect(await tracker.held(() => false)).toEqual([]);
    await reportScout(await scoutDirOf(result.scout.id), REPORT);
    const notices = namespaceNotices({ scouts: [await scoutNow(result.scout.id)] });
    expect(notices.map((notice) => [notice.key, notice.origin])).toEqual([[scoutNoticeKey(result.scout.id), "supervisor-session"]]);
  });

  test("wait: true answers the report and claims its notice, so no factory report repeats it", async () => {
    agents.isolated();
    useFakePiModels(ctx.cwd);
    const tracker = createScoutTracker({ isCoder: () => false });
    const task = fakePiPrompt(callServerTool("factory", "submit_report", { report: REPORT }));
    const { result } = await tracker.call({ type: "scout", task, params: { writes: ["map/a/b"], wait: true } }, undefined, ctx);
    expect(result).toMatchObject({ timedOut: false, scout: { state: "done" } });
    expect((await readDelivered()).has(scoutNoticeKey(result.scout.id))).toBe(true);
  });

  test.each([
    { starter: "supervisor-session", isClaimed: true },
    { starter: "other-session", isClaimed: false },
  ])("a waited report of a scout $starter started is answered whole, its notice claimed: $isClaimed", async ({ starter, isClaimed }) => {
    answerInProcess();
    const { scout } = await callAction("scouts.start", { type: "scout", task: "how a works" }, { cwd: ctx.cwd, origin: starter });
    const tracker = createScoutTracker({ isCoder: () => false });
    const waitedCall = tracker.call({ type: "scout", task: "how a works", params: { wait: true } }, undefined, ctx);
    await until(() => tracker.waiting.has(scout.id));
    await reportScout(await scoutDirOf(scout.id), REPORT);
    const { text, result } = await waitedCall;
    expect([result.scout.id, result.joined]).toEqual([scout.id, true]);
    expect(text).toContain("the answer");
    expect((await readDelivered()).has(scoutNoticeKey(scout.id))).toBe(isClaimed);
  });

  test.each([
    { fault: "no type", call: { task: "how a works" }, named: "type" },
    { fault: "an unknown type", call: { type: "painter", task: "how a works" }, named: "type" },
    { fault: "no task", call: { type: "scout" }, named: "task" },
    { fault: "a parameter of another type", call: { type: "explainer", task: "how a works", params: { length: "brief" } }, named: "params.length" },
    { fault: "a wrong value", call: { type: "scout", task: "how a works", params: { length: "huge" } }, named: "params.length" },
    { fault: "a wait that is no boolean", call: { type: "scout", task: "how a works", params: { wait: "true" } }, named: "params.wait" },
  ])("a call with $fault comes back as an error naming $named and starts nothing", async ({ call, named }) => {
    answerInProcess();
    type RegisteredTool = Parameters<ExtensionAPI["registerTool"]>[0];
    let tool: RegisteredTool | undefined;
    const pi = { registerTool: (registered: RegisteredTool) => void (tool = registered) } as unknown as ExtensionAPI;
    registerSpawnSubagentTool(pi, createScoutTracker({ isCoder: () => false }));
    const answer = await tool!.execute("call-1", call, undefined, undefined, ctx as Parameters<RegisteredTool["execute"]>[4]);
    expect(answer).toMatchObject({ isError: true, content: [{ type: "text", text: expect.stringContaining(named) }] });
    expect(await scoutDirs()).toEqual([]);
  });
});
