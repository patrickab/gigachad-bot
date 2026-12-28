/** The answers of waves.list and waves.get (`wave-answers.ts`) and the tree of the same waves (`tree-input.ts`), over the fixture of `core-test-kit.ts`. */
import { describe, expect } from "bun:test";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { ACTIONS, callAction } from "../core.ts";
import { caseSerial, caseTests, expectError, RUN } from "../base/base-test-kit.ts";
import { approvedPlanStore, caseDir, fakeRecord, makeRepo, runnerHolding, taskEntry, taskId, TASK_ENTRY, useCoreFixture, waveId, type Listing, writeSession } from "../task/core-test-kit.ts";
import { openTestPools, registeredRepo } from "../actions/actions-test-kit.ts";
import { callPoolTool, pendingMessages, postMessage } from "../agents/message-client.ts";
import { poolName, postAddress } from "../agents/messages.ts";
import { threadRecordPath } from "../agents/tool-server.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { writeAtomic } from "../base/util.ts";
import { ORCHESTRATOR_TURN_LOCK, orchestratorHome } from "../wave/orchestrator.ts";
import { lockFile } from "../base/lock.ts";
import { WAVES_LIST_FULL_PARTS, type OrchestratorView, type WavesListAnswer, type WaveListRow, type WavesListPart, type WavesListParts, type WaveView, type Unknown } from "../answers.ts";
import { markBrainstormSession, openBrainstorm } from "../plan/brainstorm.ts";
import { lookWave } from "../wave/wave-views.ts";
import { recordWaveKept } from "../wave/wave-kept.ts";
import { treeInput } from "./tree-input.ts";
import { EMPTY_TABLE, sessionTree } from "./view-fixtures.ts";
import { factoryTree, LISTED_WINDOW, type FactoryTree, type TreeRow } from "./view-rows.ts";
import { writeMapReport } from "../agents/map-use.ts";
import { taskLockPath, writeTask } from "../task/tasks.ts";
import { appendWaveEvent, createWave, RECENT_WAVES_MS } from "../wave/wave-store.ts";
import { countWaveReads, declaration, endedScout, seedOrchestratorRecord, sessionCall } from "../wave/wave-test-kit.ts";

useCoreFixture();

const test = caseTests();

describe("waves", () => {
  test("waves.list answers the orchestrator of an orchestrated wave with what it wrote, none for a wave declared with tasks", async () => {
    const repo = makeRepo();
    const declare = async (n: number, goal: string | undefined) => {
      const id = waveId(7, n);
      await createWave({ id, repo, tag: `plan/w${n}`, plan: "plan-store", ...(goal === undefined ? {} : { goal }), title: "feat: w", request: "r", branch: `main-plan-w${n}`, target: "main", base: "abc", origin: null, createdAt: new Date().toISOString(), overrides: {} });
      return id;
    };
    const orchestrated = await declare(1, "GOAL");
    const withTasks = await declare(2, undefined);
    await appendWaveEvent(withTasks, { kind: "tasks", tasks: [{ key: "t", title: "feat: T", request: "r", after: [], id: taskId(1) }] });
    const timestamp = new Date().toISOString();
    const calls = [
      { type: "toolCall", name: "contract_write", arguments: { name: "api", op: { fact: "f" } } },
      { type: "toolCall", name: "factory", arguments: { action: "waves.add", tasks: [{ key: "k", title: "feat: K" }] } },
    ];
    const session = [
      { type: "message", timestamp, message: { role: "user", content: [{ type: "text", text: "A wave needs orchestrating: its brief is in /x/brief.md, read it" }] } },
      { type: "message", timestamp, message: { role: "assistant", content: calls, usage: { input: 1, output: 1, cost: { total: 0.5 } } } },
    ];
    mkdirSync(orchestratorHome(orchestrated).dir, { recursive: true });
    writeFileSync(join(orchestratorHome(orchestrated).dir, `0_${orchestratorHome(orchestrated).sessionId}.jsonl`), session.map((entry) => JSON.stringify(entry)).join("\n"));
    await seedOrchestratorRecord(orchestrated);
    const { orchestrators } = (await callAction("waves.list", {}, { cwd: repo })) as { orchestrators: OrchestratorView[] };
    expect(orchestrators).toHaveLength(1);
    expect(orchestrators[0]).toMatchObject({ wave: orchestrated, tag: "plan/w1", usage: { cost: 0.5 }, doing: null, contracts: [{ name: "api" }], tasks: [{ key: "k" }] });
  });

  test("an orchestrator's questions show as answer what its turn sent the asking task with tasks.message, by key or id, never its last message", async () => {
    const repo = makeRepo();
    const id = waveId(7, 6);
    const at = (second: number) => `2026-01-01T00:00:${String(second).padStart(2, "0")}.000Z`;
    await createWave({ id, repo, tag: "plan/w6", plan: "plan-store", goal: "GOAL", title: "feat: w", request: "r", branch: "main-plan-w6", target: "main", base: "abc", origin: null, createdAt: at(0), overrides: {} });
    await appendWaveEvent(id, { at: at(0), kind: "task", key: "b", taskId: taskId(2), sessionId: "s" });
    const agent = { tier: "big" as const, model: "x/o", thinking: "low" as const };
    const asks = [{ task: "a", question: "Q-a" }, { task: "b", question: "Q-b" }, { task: "c", question: "Q-c" }, { task: "d", question: "Q-d" }];
    for (const [n, turn] of asks.entries()) await appendWaveEvent(id, { at: at(1 + 2 * n), kind: "orchestrator_launch", agent, turn });
    const message = (timestamp: string, role: string, content: unknown[]) => ({ type: "message", timestamp, message: { role, content } });
    const text = (value: string) => ({ type: "text", text: value });
    const sendMessage = (to: Record<string, string>, value: string, callId = "") => ({ type: "toolCall", id: callId, name: "factory", arguments: { action: "tasks.message", ...to, text: value } });
    const toolResult = (timestamp: string, toolCallId: string, isError: boolean) => ({ type: "message", timestamp, message: { role: "toolResult", toolCallId, toolName: "factory", content: [text("r")], isError } });
    const session = [
      message(at(2), "user", [text("PROMPT-a")]),
      message(at(2), "assistant", [sendMessage({ key: "a" }, "USE-X"), sendMessage({ key: "z" }, "TO-OTHER")]),
      message(at(2), "assistant", []),
      message(at(4), "user", [text("PROMPT-b")]),
      message(at(4), "assistant", [sendMessage({ id: taskId(2).slice(0, 8) }, "USE-Y")]),
      message(at(4), "assistant", [text("done, plan changed too")]),
      message(at(6), "user", [text("PROMPT-c")]),
      message(at(6), "assistant", [text("I would say Z")]),
      message(at(8), "user", [text("PROMPT-d")]),
      message(at(8), "assistant", [sendMessage({ id: "d", key: "d" }, "USE-W", "call-1")]),
      toolResult(at(8), "call-1", true),
      message(at(8), "assistant", [sendMessage({ id: "d" }, "USE-W", "call-2")]),
      toolResult(at(8), "call-2", false),
    ];
    const { dir, sessionId } = orchestratorHome(id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, `0_${sessionId}.jsonl`), session.map((entry) => JSON.stringify(entry)).join("\n"));
    await seedOrchestratorRecord(id);
    const { orchestrators } = (await callAction("waves.list", {}, { cwd: repo })) as { orchestrators: OrchestratorView[] };
    expect(orchestrators[0]?.questions).toEqual([
      { task: "a", question: "Q-a", answer: "USE-X" },
      { task: "b", question: "Q-b", answer: "USE-Y" },
      { task: "c", question: "Q-c", answer: "" },
      { task: "d", question: "Q-d", answer: "USE-W" },
    ]);
  });

  test("an orchestrator's questions list its coders' pool questions, answered with reply or tasks.message or still open", async () => {
    const repo = makeRepo();
    const id = waveId(7, 8);
    const minute = (n: number) => `2026-01-01T00:0${n}:00.000Z`;
    await createWave({ id, repo, tag: "plan/w8", plan: "plan-store", goal: "GOAL", title: "feat: w", request: "r", branch: "main-plan-w8", target: "main", base: "abc", origin: null, createdAt: minute(0), overrides: {} });
    const keys = ["replied", "older-tool", "messaged", "open", "defaulted", "not-given"];
    const tasks = keys.map((key) => taskEntry(key));
    await appendWaveEvent(id, { kind: "tasks", tasks });
    // The coder of `not-given` rests on a question asked while the turn ran.
    const waiting = { ...fakeRecord(tasks.at(-1)!.id, repo), wave: id };
    await writeTask(waiting);
    const logEntry = (customType: string, data: object) => ({ type: "custom", customType, timestamp: minute(4), data });
    writeSession(waiting, [TASK_ENTRY, logEntry("factory-question", { text: "Q-not-given" }), logEntry("factory-state", { state: "waiting_answer", round: 1, reason: "question" })]);
    await appendWaveEvent(id, { kind: "task", key: "not-given", taskId: waiting.id, sessionId: waiting.sessionId });

    const orchestrator = postAddress({ role: "orchestrator", wave: id });
    const thread = `thread-${id}`;
    await writeAtomic(threadRecordPath(thread), JSON.stringify({ role: "orchestrator", values: { [AGENT_VALUE.orchestratorWave]: id }, systemPrompt: "", startedAt: 0, workspace: repo }));
    const ask = (key: string, text: string, rest: { default: string | null; data?: { ask: { question: string } } }) =>
      postMessage({ kind: "question", pool: poolName({ kind: "coder", wave: id, key }), from: postAddress({ role: "coder", wave: id, key }), to: orchestrator, text, ...rest });
    const reply = { action: "reply", to: postAddress({ role: "coder", wave: id, key: "replied" }), message: "USE-X" };
    const olderReply = { ...reply, to: postAddress({ role: "coder", wave: id, key: "older-tool" }), message: "USE-W" };
    const closePools = await openTestPools();
    let given: string;
    let replied: { text: string; isError: boolean };
    let olderReplied: { text: string; isError: boolean };
    try {
      await ask("replied", "Q-replied\n\nwith a second paragraph", { default: null, data: { ask: { question: "Q" } } });
      await ask("older-tool", "Q-older", { default: null });
      await ask("messaged", "Q-messaged", { default: null });
      await ask("open", "Q-open", { default: null });
      await ask("defaulted", "Q-defaulted", { default: "I take Z" });
      given = (await pendingMessages(orchestrator)).map(({ text }) => `### 00:01 UTC, Message\n\n${text}\n`).join("\n");
      replied = await callPoolTool(thread, reply);
      olderReplied = await callPoolTool(thread, olderReply);
    } finally {
      await closePools();
    }
    expect(replied.isError).toBe(false);

    const message = (at: string, role: string, content: unknown[], rest: object = {}) => ({ type: "message", timestamp: at, message: { role, content, ...rest } });
    const text = (value: string) => ({ type: "text", text: value });
    const toolCall = (callId: string, name: string, args: object) => ({ type: "toolCall", id: callId, name, arguments: args });
    const refusedReply = { ...reply, message: "REFUSED" };
    const { dir, sessionId } = orchestratorHome(id);
    const session = [
      message(minute(1), "user", [text(given)]),
      message(minute(1), "assistant", [toolCall("c1", "intercom", refusedReply), toolCall("c2", "intercom", reply), toolCall("c5", "factory_message", olderReply)]),
      message(minute(1), "toolResult", [text("Several questions are open")], { toolCallId: "c1", isError: true }),
      message(minute(1), "toolResult", [text(replied.text)], { toolCallId: "c2", isError: false }),
      message(minute(1), "toolResult", [text(olderReplied.text)], { toolCallId: "c5", isError: false }),
      // The turn was cut short: the next one is given the same messages.
      message(minute(2), "user", [text(given)]),
      message(minute(2), "assistant", [toolCall("c3", "factory", { action: "tasks.message", wave: id, key: "messaged", text: "USE-Y" })]),
      message(minute(3), "assistant", [toolCall("c4", "factory", { action: "tasks.message", wave: id, key: "replied", text: "NO-ANSWER" })]),
    ];
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, `0_${sessionId}.jsonl`), session.map((entry) => JSON.stringify(entry)).join("\n"));
    await seedOrchestratorRecord(id);

    const { orchestrators } = (await callAction("waves.list", {}, { cwd: repo })) as { orchestrators: OrchestratorView[] };
    expect(orchestrators[0]?.questions).toEqual([
      { task: "replied", question: "Q-replied\n\nwith a second paragraph", answer: "USE-X" },
      { task: "older-tool", question: "Q-older", answer: "USE-W" },
      { task: "messaged", question: "Q-messaged", answer: "USE-Y" },
      { task: "open", question: "Q-open", answer: "" },
      { task: "defaulted", question: "Q-defaulted", answer: "" },
      { task: "not-given", question: "Q-not-given", answer: "" },
    ]);
  });

  test("an orchestrator's doing and questions with their answers come from the wave's launches; a launch without a turn shows no subject", async () => {
    const repo = makeRepo();
    const id = waveId(7, 5);
    const at = (second: number) => `2026-01-01T00:00:0${second}.000Z`;
    await createWave({ id, repo, tag: "plan/w5", plan: "plan-store", goal: "GOAL", title: "feat: w", request: "r", branch: "main-plan-w5", target: "main", base: "abc", origin: null, createdAt: at(0), overrides: {} });
    const agent = { tier: "big" as const, model: "x/o", thinking: "low" as const };
    await appendWaveEvent(id, { at: at(1), kind: "orchestrator_launch", agent, turn: { task: "a", question: "Which?" } });
    await appendWaveEvent(id, { at: at(3), kind: "orchestrator_launch", agent });
    const message = (timestamp: string, role: string, text: string) => ({ type: "message", timestamp, message: { role, content: [{ type: "text", text }] } });
    const answer = { type: "toolCall", name: "factory", arguments: { action: "tasks.message", key: "a", text: "USE-X" } };
    const session = [message(at(2), "user", "PROMPT-1"), { type: "message", timestamp: at(2), message: { role: "assistant", content: [answer] } }, message(at(4), "user", "PROMPT-2"), message(at(4), "assistant", "ok")];
    const { dir, sessionId } = orchestratorHome(id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, `0_${sessionId}.jsonl`), session.map((entry) => JSON.stringify(entry)).join("\n"));
    await seedOrchestratorRecord(id);
    await lockFile(join(dir, ORCHESTRATOR_TURN_LOCK), "a turn runs");
    const orchestratorOf = async () => ((await callAction("waves.list", {}, { cwd: repo })) as { orchestrators: OrchestratorView[] }).orchestrators[0];

    expect(await orchestratorOf()).toMatchObject({ doing: null, questions: [{ task: "a", question: "Which?", answer: "USE-X" }] });
    await appendWaveEvent(id, { at: at(5), kind: "orchestrator_launch", agent, turn: "relaying" });
    expect(await orchestratorOf()).toMatchObject({ doing: "relaying" });
    await appendWaveEvent(id, { at: at(6), kind: "orchestrator_launch", agent, turn: { task: "b", question: "Why?" } });
    expect(await orchestratorOf()).toMatchObject({ doing: { task: "b" } });
  });

  test("waves.list answers the agents table, with origin also the session's agents outside its waves; the tree shows the same work", async () => {
    const repo = makeRepo();
    const store = `team/plan-${caseSerial()}`;
    const id = waveId(6, 1);
    await createWave({ id, repo, tag: "p/w1", plan: store, title: "feat: p/w1", request: "r", branch: "main-p-w1", target: "main", base: "abc", origin: "session-a", createdAt: new Date().toISOString(), overrides: {} });
    await appendWaveEvent(id, { kind: "tasks", tasks: [{ key: "t", title: "feat: T", request: "r", after: [], id: taskId(1) }] });
    const inWave = { ...fakeRecord(taskId(1), repo), wave: id, origin: "session-a" };
    const outsideA = { ...fakeRecord(taskId(2), repo), origin: "session-a" };
    const outsideB = { ...fakeRecord(taskId(3), repo), origin: "session-b" };
    for (const record of [inWave, outsideA, outsideB]) {
      await writeTask(record);
      writeSession(record, [TASK_ENTRY]);
    }
    await appendWaveEvent(id, { kind: "task", key: "t", taskId: inWave.id, sessionId: inWave.sessionId });
    const list = async (params: object) => (await callAction("waves.list", params, { cwd: repo })) as Listing;

    const all = await list({});
    const look = await lookWave(id);
    const treeOfAll = factoryTree(await treeInput([look], { window: LISTED_WINDOW }), new Date().toISOString());
    expect(treeOfAll.now.map((row) => [row.id, row.name])).toEqual([[`now/wave:${id}`, basename(repo)]]);
    expect(treeOfAll.plans.map((row) => [row.id, row.rows.map((child) => child.id)])).toEqual([[`plans/plan:${store}`, [`plans/wave:${id}`]]]);
    const waveAgents = look.agents.map((agent) => agent.id);
    expect(all.agents.rows.map((agent) => agent.id)).toEqual(waveAgents);
    expect(waveAgents).toContain(`coder:${inWave.id}`);

    const sessionA = await list({ origin: "session-a", all: true });
    expect(sessionA.agents.rows.map((agent) => [agent.id, agent.wave])).toContainEqual([`coder:${outsideA.id}`, null]);

    const sessionB = await list({ origin: "session-b", all: true });
    expect(sessionB.waves).toEqual([]);
    const treeOfB = await sessionTree("session-b", { isWholeHistory: true });
    expect(treeOfB).toMatchObject({ header: { perTask: { cost: null, time: null } } });
    expect(treeOfB.now.map((row) => row.id)).toEqual([`now/coder:${outsideB.id}`]);
    expect(sessionB.agents.rows.map((agent) => agent.id)).toEqual([`coder:${outsideB.id}`]);
  });

  test("waves.list {origin}: the waves a session declared; {open: true}: those not merged or cancelled; both with repo and tag", async () => {
    const repo = await registeredRepo();
    const wave = async (n: number, tag: string, origin: string | null, stage?: "merged" | "cancelled" | "blocked", waveRepo = repo) => {
      const id = `5a000000-${RUN}-4000-8000-00000000000${n}`;
      await createWave({ id, repo: waveRepo, tag, plan: null, title: `feat: wave ${tag}`, request: "r", branch: `main-${tag}`, target: "main", base: "abc", origin, createdAt: `2026-01-01T00:00:0${n}.000Z`, overrides: {} });
      if (stage !== undefined) await appendWaveEvent(id, { kind: "stage", stage, reason: stage === "blocked" ? "infra" : null });
    };
    await wave(1, "o/w1", "session-a", "merged");
    await wave(2, "o/w2", "session-a", "blocked");
    await wave(3, "o/w3", "session-b", "cancelled");
    await wave(4, "p/w4", "session-a");
    await wave(5, "o/w5", null, undefined, "/elsewhere");
    const list = async (params: object) => ((await callAction("waves.list", params, { cwd: repo })) as { waves: WaveView[] }).waves.map((wave) => wave.tag);
    expect(await list({ origin: "session-a" })).toEqual(["o/w1", "o/w2", "p/w4"]);
    expect(await list({ origin: "session-c" })).toEqual([]);
    expect(await list({ open: true })).toEqual(["o/w2", "p/w4", "o/w5"]);
    expect(await list({ open: false })).toEqual(["o/w1", "o/w2", "o/w3", "p/w4", "o/w5"]);
    expect(await list({ origin: "session-a", open: true, tag: "o" })).toEqual(["o/w2"]);
    expect(await list({ open: true, repo })).toEqual(["o/w2", "p/w4"]);
    await expectError(list({ origin: "" }), "invalid");
    await expectError(list({ open: "yes" }), "invalid");
  });

  test("plans.get of a plan with several waves, and waves.get, list the open waves once and read no unrelated ended wave", async () => {
    const repo = await registeredRepo();
    const { plan } = await approvedPlanStore(repo);
    const [first, second, open, ended] = [waveId(5, 1), waveId(5, 2), waveId(5, 3), waveId(5, 4)];
    for (const [id, tag] of [[first, "r/first"], [second, "r/second"]] as const) await createWave(declaration(id, { repo, tag, plan: plan.plan }));
    await createWave(declaration(open, { repo, tag: "r/open", plan: null }));
    await createWave(declaration(ended, { repo, tag: "r/ended", plan: null }));
    await appendWaveEvent(ended, { kind: "stage", stage: "merged", reason: null });

    for (const [action, params] of [["plans.get", { plan: plan.plan }], ["waves.get", { id: first }]] as const) {
      const reads = countWaveReads();
      try {
        await callAction(action, params, { cwd: repo });
        // Each listing of the open waves reads the unrelated one once.
        expect([reads.of(open), reads.of(ended)]).toEqual([1, 0]);
      } finally {
        reads.restore();
      }
    }
  });

  test("a session's tree: an ended wave outside the listing window stands in history from its fold, its plan row with the map of map-report.json", async () => {
    const repo = await registeredRepo();
    const store = `team/plan-${caseSerial()}`;
    const [recent, old, otherSession] = [waveId(7, 1), waveId(7, 2), waveId(7, 3)];
    const longAgo = new Date(Date.now() - 2 * RECENT_WAVES_MS).toISOString();
    const waves: [string, string, string, string | null][] = [[recent, "t/recent", "session-a", null], [old, "t/old", "session-a", store], [otherSession, "t/other", "session-b", null]];
    for (const [id, tag, origin, plan] of waves) {
      await createWave({ id, repo, tag, plan, title: `feat: ${tag}`, request: "r", branch: `main-${tag}`, target: "main", base: "abc", origin, createdAt: longAgo, overrides: {} });
    }
    await appendWaveEvent(recent, { kind: "stage", stage: "merged", reason: null });
    for (const id of [old, otherSession]) {
      await appendWaveEvent(id, { at: longAgo, kind: "stage", stage: "cancelled", reason: null });
      const run = { id: `reviewer:${id}`, type: "reviewer" as const, origin: null, plan: null, wave: id, task: null, started: longAgo, time: 0, usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, cost: 1.5 }, firstTurn: null, active: false };
      const tasks = ["a", "b"].map((key) => ({ key, id: `${key}-${id}`, role: "coder" as const, state: "done" as const, time: 0 }));
      await appendWaveEvent(id, { at: longAgo, kind: "kept", runs: [run], tasks, began: longAgo, ended: longAgo, table: EMPTY_TABLE });
    }
    const report = { pagesDelivered: 4, pagesCurrent: 3, confirms: 2, replacements: 1, refusedWrites: 0, pagesCited: 5, orchestratorReadsBeforeFirstTask: [] };
    await writeMapReport(store, report);

    const listing = (await callAction("waves.list", { origin: "session-a" }, { cwd: repo })) as Listing;
    expect(listing.waves.map((wave) => wave.id)).toEqual([recent]);
    const tree = await sessionTree("session-a");
    const planRow = tree.history.find((row) => row.kind === "plan")!;
    expect(planRow).toMatchObject({ id: `history/plan:${store}`, cost: 1.5, map: { pagesDelivered: 4, pagesCurrent: 3, pagesCited: 5, confirms: 2, replacements: 1, refusedWrites: 0 } });
    expect(planRow.rows.map((row) => [row.id, row.description, row.count])).toEqual([[`history/wave:${old}`, "t/old", { done: 2, total: 2, of: "tasks" }]]);
    expect(tree.history.map((row) => row.id)).toEqual([`history/wave:${recent}`, `history/plan:${store}`]);
    expect(tree.header.cost).toBe(1.5);
  });

  test("waves.list {origin}: an ended wave outside the window reads the same from its kept record, computed without one, as looked; one that cannot be computed is unknown", async () => {
    const repo = await registeredRepo();
    const origin = `session-kept-${caseSerial()}`;
    const store = `team/plan-${caseSerial()}`;
    const longAgo = new Date(Date.now() - 2 * RECENT_WAVES_MS).toISOString();
    const [old, broken] = [waveId(6, 1), waveId(6, 2)];
    for (const [id, tag] of [[old, "k/old"], [broken, "k/broken"]] as const) {
      await createWave({ id, repo, tag, plan: store, title: `feat: ${tag}`, request: "r", branch: `main-${tag}`, target: "main", base: "abc", origin, createdAt: longAgo, overrides: {} });
    }
    const coder = { ...fakeRecord(taskId(1), repo), wave: old, origin, createdAt: longAgo };
    await writeTask(coder);
    const usageEntry = { type: "usage", kind: "cache_warm", timestamp: TASK_ENTRY.timestamp, usage: { input: 5, output: 0, cost: { total: 0.25 } } };
    const doneEntry = { type: "custom", customType: "factory-state", timestamp: new Date(Date.parse(TASK_ENTRY.timestamp) + 60_000).toISOString(), data: { state: "done", round: 1, reason: "" } };
    writeSession(coder, [TASK_ENTRY, { type: "message", timestamp: TASK_ENTRY.timestamp, message: { role: "assistant", content: [], usage: { input: 10, output: 1, cost: { total: 0.5 } } } }, usageEntry, doneEntry]);
    await appendWaveEvent(old, { kind: "tasks", tasks: [{ key: "t", title: coder.title, request: "r", after: [], id: coder.id }] });
    await appendWaveEvent(old, { kind: "task", key: "t", taskId: coder.id, sessionId: coder.sessionId });
    await appendWaveEvent(old, { at: longAgo, kind: "stage", stage: "merged", reason: null });
    await appendWaveEvent(broken, { at: longAgo, kind: "stage", stage: "cancelled", reason: null });
    // The plan has no wave inside the window: its own agents count in the totals all the same.
    await endedScout({ kind: "plan", id: store }, repo, store, longAgo, [sessionCall(longAgo, 0.25)]);

    type Read = { listing: Listing & { unknown: Unknown[] }; tree: FactoryTree };
    const read = async (isWholeHistory = false): Promise<Read> => ({
      listing: (await callAction("waves.list", { origin, all: isWholeHistory }, { cwd: repo })) as Read["listing"],
      tree: await sessionTree(origin, { isWholeHistory }),
    });
    const oldRow = (tree: FactoryTree) => {
      const { cost, count, time } = tree.history[0]!.rows.find((row) => row.id.endsWith(old))!;
      return { cost, count, time };
    };
    const numbers = ({ listing, tree }: Read) => ({ header: tree.header, totals: listing.agents.totals, old: oldRow(tree) });
    const computed = await read();
    await recordWaveKept(old);
    const kept = await read();
    const looked = await read(true);
    expect(numbers(kept)).toEqual(numbers(computed));
    expect(numbers(kept).old).toEqual(numbers(looked).old);
    expect(kept.tree.header.cost).toBe(1);
    expect(kept.listing.agents.totals).toEqual(looked.listing.agents.totals);

    // An orchestrator session that cannot be read: the wave without kept record cannot be computed.
    mkdirSync(join(orchestratorHome(broken).dir, `0_${orchestratorHome(broken).sessionId}.jsonl`), { recursive: true });
    await seedOrchestratorRecord(broken);
    const { listing, tree } = await read();
    const named = [expect.objectContaining({ kind: "wave", id: broken })];
    expect([listing.unknown, tree.unknown]).toEqual([named, named]);
    expect(tree.history[0]!.rows.map((row) => row.id)).toEqual([`history/wave:${old}`]);
  });

  test("a session's tree: a wave folded from its kept log has a time on every row", async () => {
    const repo = await registeredRepo();
    const [recent, old] = [waveId(8, 1), waveId(8, 2)];
    const minutesAgo = (minutes: number) => new Date(Date.now() - minutes * 60_000).toISOString();
    const longAgo = new Date(Date.now() - 2 * RECENT_WAVES_MS).toISOString();
    await createWave({ id: recent, repo, tag: "m/recent", plan: null, title: "feat: recent", request: "r", branch: "main-m-recent", target: "main", base: "abc", origin: "session-a", createdAt: minutesAgo(3), overrides: {} });
    await createWave({ id: old, repo, tag: "m/old", plan: null, title: "feat: old", request: "r", branch: "main-m-old", target: "main", base: "abc", origin: "session-a", createdAt: longAgo, overrides: {} });
    const record = { ...fakeRecord(taskId(1), repo), wave: recent, origin: "session-a" };
    await writeTask(record);
    const twoMinutesLater = new Date(Date.parse(TASK_ENTRY.timestamp) + 2 * 60_000).toISOString();
    writeSession(record, [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: twoMinutesLater, data: { state: "done", round: 1, reason: "" } }]);
    await appendWaveEvent(recent, { kind: "tasks", tasks: [{ key: "t", title: record.title, request: "r", after: [], id: record.id }] });
    await appendWaveEvent(recent, { kind: "task", key: "t", taskId: record.id, sessionId: record.sessionId });
    await appendWaveEvent(recent, { kind: "stage", stage: "merged", reason: null });
    await appendWaveEvent(old, { at: longAgo, kind: "stage", stage: "merged", reason: null });
    await appendWaveEvent(old, { at: longAgo, kind: "kept", runs: [], tasks: [], began: longAgo, ended: longAgo, table: EMPTY_TABLE });

    const tree = await sessionTree("session-a");
    const allRows = (rows: TreeRow[]): TreeRow[] => rows.flatMap((row) => [row, ...allRows(row.rows)]);
    const times = allRows([...tree.now, ...tree.plans, ...tree.history]).flatMap((row) => (row.time === null ? [] : [row.time]));
    expect(times.length).toBeGreaterThan(1);
    expect(times.every(Number.isFinite)).toBe(true);
  });

  /** A session with a brainstorm, a listed wave at work, an ended one outside the listing and an active task of its own. */
  async function sessionWithWork(): Promise<{ origin: string; repo: string; brainstormStore: string; listed: string }> {
    const repo = await registeredRepo();
    const origin = `session-parts-${caseSerial()}`;
    const store = `team/plan-${caseSerial()}`;
    const longAgo = new Date(Date.now() - 2 * RECENT_WAVES_MS).toISOString();
    const [listed, old] = [waveId(9, 1), waveId(9, 2)];
    for (const [id, tag, createdAt] of [[listed, "s/listed", new Date().toISOString()], [old, "s/old", longAgo]] as const) {
      await createWave({ id, repo, tag, plan: store, title: `feat: ${tag}`, request: "r", branch: `main-${tag}`, target: "main", base: "abc", origin, createdAt, overrides: {} });
    }
    const run = { id: `reviewer:${old}`, type: "reviewer" as const, origin, plan: store, wave: old, task: null, started: longAgo, time: 0, usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, cost: 1.5 }, firstTurn: null, active: false };
    await appendWaveEvent(old, { at: longAgo, kind: "stage", stage: "merged", reason: null });
    await appendWaveEvent(old, { at: longAgo, kind: "kept", runs: [run], tasks: [], began: longAgo, ended: longAgo, table: EMPTY_TABLE });
    const outside = { ...fakeRecord(taskId(1), repo), origin };
    await writeTask(outside);
    writeSession(outside, [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: TASK_ENTRY.timestamp, data: { state: "running", round: 1, reason: "start" } }]);
    await runnerHolding(taskLockPath(outside.id), outside.sessionId, { ...process.env, FAKE_RUNNER_END: join(caseDir, "runner-end") });
    const brainstorm = await openBrainstorm(repo);
    await brainstorm.logs.idea.add({ title: "An idea", text: "t", priority: 1 }, origin);
    await markBrainstormSession(origin, repo);
    return { origin, repo, brainstormStore: brainstorm.store, listed };
  }

  /** `value` without what the clock moves between two calls. */
  const atRest = (value: unknown): unknown => JSON.parse(JSON.stringify(value, (key, inner) => (key === "time" || key === "throughput" ? null : inner)));

  test("waves.list answers exactly the parts asked, each as in the full answer, the short ones as what they shorten", async () => {
    const { origin, repo, listed } = await sessionWithWork();
    const list = async (parts?: readonly WavesListPart[]) => (await callAction("waves.list", { origin, ...(parts === undefined ? {} : { parts }) }, { cwd: repo })) as WavesListAnswer & Pick<WavesListParts, "cost">;
    const full = await list();

    expect(Object.keys(full).sort()).toEqual(["version", ...WAVES_LIST_FULL_PARTS].sort());
    expect(full.waves.map((wave) => wave.id)).toEqual([listed]);
    expect(full.agents.rows.some((agent) => agent.active)).toBe(true);
    expect(full.brainstorm).not.toBeNull();
    const { cost } = await list(["cost"]);
    expect(cost).toBe(1.5);
    for (const part of WAVES_LIST_FULL_PARTS) {
      expect(atRest(await list([part]))).toEqual(atRest({ version: full.version, [part]: full[part] }));
    }
    const [wave] = full.waves;
    const { id, tag, title, stage, reason, running, interrupted, attention, counts, createdAt, usage } = wave!;
    const waveRow = { id, tag, repo, title, stage, reason, running, interrupted, attention, counts, origin, createdAt, usage, endedAt: null, tasks: wave!.tasks.map((task) => ({ id: task.id, state: task.state })) };
    expect(atRest(await list(["waveRows", "activeAgents", "cost"]))).toEqual(
      atRest({ version: full.version, waveRows: [waveRow], activeAgents: full.agents.rows.filter((agent) => agent.active), cost }),
    );
  });

  test("a wave row's endedAt is its merge's time, else its last review's, else null", async () => {
    const repo = makeRepo();
    const review = (round: number, at: string) => ({ at, kind: "review" as const, round, sessionId: null, agent: { tier: "small" as const, model: "a/b", thinking: null }, verdict: "rejected" as const, status: "ok", findings: [], usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0 }, wallMs: 0 });
    const declare = async (n: number) => {
      const id = waveId(7, n);
      await createWave({ id, repo, tag: `plan/w${n}`, plan: null, title: "feat: w", request: "r", branch: `main-w${n}`, target: "main", base: "abc", origin: null, createdAt: new Date().toISOString(), overrides: {} });
      return id;
    };
    const [unreviewed, reviewed, merged] = [await declare(1), await declare(2), await declare(3)];
    const [earlier, later, mergedAt] = ["2026-01-01T00:00:00.000Z", "2026-01-02T00:00:00.000Z", "2026-01-03T00:00:00.000Z"];
    for (const id of [reviewed, merged]) {
      await appendWaveEvent(id, review(1, earlier));
      await appendWaveEvent(id, review(2, later));
    }
    await appendWaveEvent(merged, { at: mergedAt, kind: "merge", from: "abc", to: "def" });

    const { waveRows } = (await callAction("waves.list", { parts: ["waveRows"] }, { cwd: repo })) as unknown as { waveRows: WaveListRow[] };

    expect(Object.fromEntries(waveRows.map((row) => [row.id, row.endedAt]))).toEqual({ [unreviewed]: null, [reviewed]: later, [merged]: mergedAt });
  });

  test("waves.list computes no part it was not asked for: what only that part reads may be unreadable", async () => {
    const { origin, repo, brainstormStore } = await sessionWithWork();
    const list = (parts?: readonly WavesListPart[]) => callAction("waves.list", { origin, ...(parts === undefined ? {} : { parts }) }, { cwd: repo });
    // The brainstorm's logs are read for these two alone.
    const readers = ["brainstorm", "unknown"] as const satisfies readonly WavesListPart[];
    const ideas = join(process.env.MEMORY_STORE_ROOT!, brainstormStore, "run", "idea.jsonl");
    rmSync(ideas);
    mkdirSync(ideas);

    await expect(list()).rejects.toThrow();
    for (const part of readers) await expect(list([part])).rejects.toThrow();
    const others = [...WAVES_LIST_FULL_PARTS.filter((part) => !(readers as readonly string[]).includes(part)), "waveRows", "activeAgents", "cost"] as const;
    expect(Object.keys(await list(others)).sort()).toEqual(["version", ...others].sort());
  });

  test("the card of waves.get of a wave that stands still reads `standing still` with its reason", async () => {
    const repo = await registeredRepo();
    const id = `5b000000-${RUN}-4000-8000-000000000009`;
    await createWave({ id, repo, tag: "g/w9", plan: null, title: "feat: w", request: "r", branch: "main-g9", target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    // The task `b` waits for was removed: it can never start.
    await appendWaveEvent(id, { kind: "tasks", tasks: [{ ...taskEntry("b"), after: ["a"] }] });
    await appendWaveEvent(id, { kind: "stage", stage: "building", reason: null });
    const answer = await callAction("waves.get", { id });
    const card = [ACTIONS["waves.get"].view!(answer, { id })].flat()[0];
    expect(card.state).toBe("standing still");
    expect(card.rows?.find((row) => row.label === "why")?.text).toBe(answer.wave.standstill!.reason);
  });

  test("waves.get answers the wave's contracts and each task's request and files", async () => {
    const repo = await registeredRepo();
    const declare = async (n: number, contracts?: string[]) => {
      const id = `5b000000-${RUN}-4000-8000-00000000000${n}`;
      await createWave({ id, repo, tag: `g/w${n}`, plan: null, title: "feat: w", request: "r", branch: `main-g${n}`, target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {}, ...(contracts ? { contracts } : {}) });
      return id;
    };
    const id = await declare(1, ["api"]);
    await appendWaveEvent(id, { kind: "tasks", tasks: [{ ...taskEntry("a"), files: ["src/a.ts", "docs/"] }, taskEntry("b")] });
    await appendWaveEvent(id, { kind: "update", key: "b", request: "do b again" });
    const { wave } = (await callAction("waves.get", { id })) as { wave: { contracts: string[]; tasks: { key: string; request: string; files?: string[] }[] } };
    expect(wave.contracts).toEqual(["api"]);
    expect(wave.tasks.find((task) => task.key === "a")).toMatchObject({ request: "do a", files: ["src/a.ts", "docs/"] });
    const b = wave.tasks.find((task) => task.key === "b")!;
    expect(b.request).toBe("do b again");
    expect("files" in b).toBe(false);
    const bare = (await callAction("waves.get", { id: await declare(2) })) as { wave: { contracts: string[] } };
    expect(bare.wave.contracts).toEqual([]);
  });

  test("waves.get answers a finding with its text derived and the new fields beside it", async () => {
    const id = waveId(8, 1);
    await createWave({ id, repo: await registeredRepo(), tag: "g/w1", plan: null, title: "feat: w", request: "r", branch: "main-g1", target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    const finding = { id: "f1", file: "a.ts", line: 1, severity: "medium" as const, claim: "the claim", failing_scenario: "the scenario", fix: "the fix" };
    const review = { round: 1, sessionId: null, agent: { tier: "small" as const, model: "a/b", thinking: null }, verdict: "approved" as const, status: "ok", findings: [finding], usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0 }, wallMs: 0 };
    await appendWaveEvent(id, { kind: "task_review", key: "a", taskId: taskId(1), tree: "t", base: "b", change: "c", contracts: null, ...review });
    await appendWaveEvent(id, { kind: "review", ...review });
    const { wave } = (await callAction("waves.get", { id })) as { wave: Pick<WaveView, "reviews" | "minors"> & { taskReviews: WaveView["reviews"] } };
    const answered = [...wave.reviews, ...wave.taskReviews].flatMap((each) => each.findings);
    expect(answered).toHaveLength(2);
    for (const each of answered) {
      expect(each).toMatchObject(finding);
      expect([finding.claim, finding.failing_scenario, finding.fix].filter((part) => !each.text.includes(part))).toEqual([]);
    }
    const { severity: _severity, ...minor } = finding;
    expect(wave.minors).toEqual([{ round: 1, ...minor, text: answered[0]!.text }]);
  });
});
