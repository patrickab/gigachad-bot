/**
 * The `figures.export` answer through its action (contract factory-figures-answer): its figures against those of
 * `insights` and `waves.table`, its keys over two exports, `from`, a gate run's outcome and that no text gets out.
 */
import { afterEach, expect } from "bun:test";
import type { SessionFigures, WaveTableRow } from "../answers.ts";
import { recordRunFact, type GateFact } from "../base/run-facts.ts";
import { INFRA_EXIT, KILLED_EXIT } from "../task/state.ts";
import { callAction } from "../core.ts";
import { pointClientAt } from "../agents/message-client.ts";
import type { MessageTrace } from "../agents/message-host.ts";
import { derivedMessageId } from "../agents/messages.ts";
import type { Kept } from "../agents/metrics.ts";
import { appendWaveEvents, createWave } from "../wave/wave-store.ts";
import type { WaveEvent } from "../wave/wave-record.ts";
import { appendWorkspaceReview } from "../workspace/workspace-review-log.ts";
import { declaration, REVIEWER, useWaveFixture, uuid } from "../wave/wave-test-kit.ts";

const test = useWaveFixture();
afterEach(() => pointClientAt(null));

const COVERED = uuid(1);
const UNCOVERED = uuid(2);
const LATER = uuid(3);
const PLAN = "repo/plan-a";
const RELEASE = "ab12000000000000000000000000000000000000";
/** In every text of the records that must not get out. */
const TEXT = "SECRET";
const USAGE = { input: 100, output: 50, cacheRead: 20, cacheWrite: 10, cost: 0.5 };

/** `minute` of the wave's hour. */
const at = (hour: number, minute: number): string => new Date(Date.UTC(2026, 0, 1, hour, minute)).toISOString();
const taskId = (wave: string, key: string): string => `${wave}-${key}`;

const FIGURES: SessionFigures = {
  output: { total: 50, reasoning: 5, toolArguments: 10, text: 35 },
  input: { total: 130, cacheRead: 20, cacheWrite: 10, uncached: 100 },
  tools: { read: { calls: 3, outTokens: 4, inTokens: 70 }, bash: { calls: 1, outTokens: 2, inTokens: 9 } },
  failedCalls: 1,
  turns: 4,
  peakContext: 90,
  waitingMs: 0,
};

/** The rows of a wave's table: of the covered wave with every figure, else with none. */
function tableRows(wave: string, hour: number, isCovered: boolean): WaveTableRow[] {
  const known = isCovered ? { tier: "small" as const, model: "p/small", figures: FIGURES, wallMs: 600_000, cost: 0.5 } : { tier: null, model: null, figures: null, wallMs: null, cost: null };
  const rounds = [
    { round: 1, trigger: "start" as const, startedAt: at(hour, 5), endedAt: at(hour, 20), cost: 0.3 },
    { round: 2, trigger: "gates" as const, startedAt: at(hour, 20), endedAt: at(hour, 30), cost: 0.2 },
  ];
  const time = isCovered ? { modelMs: 300_000, toolsMs: 200_000, reviewMs: 60_000, rounds } : null;
  return [
    { role: "orchestrator", name: "orchestrator", id: `orchestrator:${wave}`, ...known, orchestrator: { beforeFirstTask: null, tasksCut: 2, longestChain: 1, relays: { changed: 0, acknowledged: 0 } } },
    { role: "coder", name: `${TEXT} task`, id: `coder:${taskId(wave, "a")}`, ...known, coder: { outputBeforeFirstChange: null, linesChanged: null, linesPerThousandOutput: null, rounds: [{ round: 2, trigger: "gates" }], time } },
    { role: "reviewer", name: "reviewer", id: `reviewer:${wave}`, ...known, reviewer: { findings: { critical: 0, high: 1, medium: 2 }, reviews: { approved: 1, rejected: 1, failed: 0 }, tokensPerReview: null, changeFindings: { total: 1, ledToChange: null } } },
    { role: "scout", name: `${TEXT} concern`, id: `scout:${wave}`, ...known, scout: { tokensPerReport: null } },
  ];
}

function keptRecord(wave: string, hour: number, isCovered: boolean): Kept {
  const rows = tableRows(wave, hour, isCovered);
  const usage = isCovered ? USAGE : null;
  const taskOf = (row: WaveTableRow) => (row.role === "coder" ? taskId(wave, "a") : null);
  const longestChain = isCovered ? { keys: ["a"], ms: 900_000, codingMs: 600_000, notCodingMs: { reviewing: 240_000, gates: 60_000 } } : null;
  return {
    runs: rows.map((row) => ({ id: row.id, type: row.role, origin: null, plan: PLAN, wave, task: taskOf(row), started: at(hour, 5), time: row.wallMs, usage, firstTurn: null, active: false })),
    tasks: [
      { key: "a", id: taskId(wave, "a"), role: "coder", state: isCovered ? "done" : "cancelled", time: isCovered ? 900_000 : null },
      { key: "b", id: taskId(wave, "b"), role: "documenter", state: "pending", time: null },
    ],
    began: at(hour, 0),
    ended: at(hour, 50),
    table: { wave, tag: `plan/${wave}`, plan: PLAN, at: at(hour, 50), rows, byRole: {}, flow: { coders: null, longestChain, idleMs: 0 }, estimated: `${TEXT} note` },
  };
}

/** A finished wave whose hour is `hour`: merged and with run facts when `isCovered`, else cancelled and without. */
async function finishedWave(id: string, hour: number, isCovered: boolean): Promise<void> {
  await createWave(declaration(id, { tag: `plan/${id}`, plan: PLAN, title: `${TEXT} title`, request: `${TEXT} request`, createdAt: at(hour, 0) }));
  const review = { sessionId: null, agent: REVIEWER, findings: [{ file: "a.ts", line: 1, severity: "high" as const, text: `${TEXT} finding` }], usage: USAGE, wallMs: 60_000 };
  const events: WaveEvent[] = [
    { at: at(hour, 1), kind: "tasks", tasks: ["a", "b"].map((key) => ({ key, title: `${TEXT} ${key}`, request: `${TEXT} do`, after: [], id: taskId(id, key) })) },
    { at: at(hour, 5), kind: "task", key: "a", taskId: taskId(id, "a"), sessionId: `session-${id}` },
    { at: at(hour, 25), kind: "task_review", key: "a", taskId: taskId(id, "a"), round: 1, tree: "t", base: "b", change: "c", contracts: null, verdict: "rejected", status: "ok", ...review },
    { at: at(hour, 40), kind: "review", round: 1, scope: "whole", report: `${TEXT} report`, verdict: "approved", status: "ok", ...review },
    ...(isCovered ? [{ at: at(hour, 50), kind: "merge" as const, from: "a", to: "b" }] : []),
    { at: at(hour, 50), kind: "stage", stage: isCovered ? "merged" : "cancelled", reason: null },
    { at: at(hour, 51), kind: "kept", ...keptRecord(id, hour, isCovered) },
  ];
  await appendWaveEvents(id, events);
  if (isCovered) await recordFacts(id, hour);
}

async function recordFacts(wave: string, hour: number): Promise<void> {
  await recordRunFact({ fact: "wave", at: at(hour, 0), wave, plan: PLAN, repo: "/repo", base: "main", factoryYaml: `${TEXT}: yaml` });
  for (const role of ["orchestrator", "coder"] as const) {
    const agent = role === "coder" ? `coder:${taskId(wave, "a")}` : `orchestrator:${wave}`;
    const parts = [{ name: "prompt", kind: "systemPrompt" as const, text: `${TEXT} system prompt` }, { name: "brief", kind: "brief" as const, text: `${TEXT} brief` }];
    await recordRunFact({ fact: "launch", at: at(hour, 5), agent, role, wave, plan: PLAN, session: `${wave}-${role}`, model: "small", provider: "p", tier: "small", thinking: null, release: RELEASE, parts });
    await recordRunFact({ fact: "span", wave, kind: "agent", agent, startedAt: at(hour, 5), endedAt: at(hour, 15) });
  }
  await recordGate({ wave, plan: PLAN, task: "a", queuedAt: at(hour, 16), startedAt: at(hour, 18), endedAt: at(hour, 20) }, 1);
}

const NO_SCOPE = { wave: null, plan: null, task: null };

/** A gate run whose only step ended with `exit`. */
async function recordGate(gate: Pick<GateFact, "wave" | "plan" | "task" | "queuedAt" | "startedAt" | "endedAt">, exit: number): Promise<void> {
  await recordRunFact({ fact: "gate", kind: "task", ...gate, steps: [{ name: "bun test", durationMs: 60_000, exit }], passed: exit === 0, tests: null, flaky: [`${TEXT} flaky test`] });
}

test("a covered and an uncovered wave have the figures of insights and waves.table, unknown ones null", async () => {
  await finishedWave(COVERED, 10, true);
  await finishedWave(UNCOVERED, 12, false);

  const figures = await callAction("figures.export");
  const insights = await callAction("insights");
  expect(figures).toMatchObject({ version: 1, release: null });

  for (const wave of [COVERED, UNCOVERED]) {
    const row = figures.waves.find((candidate) => candidate.wave === wave)!;
    const { release, reviews: _reviews, ...measures } = insights.measures!.find((candidate) => candidate.wave === wave)!;
    expect(row).toMatchObject({ ...measures, launchRelease: release });
    const { wallMs, agentMs } = insights.parallelism.waves.find((candidate) => candidate.wave === wave)!;
    expect(row).toMatchObject({ wallMs, agentMs });
    const parts = insights.runtime.waves.find((candidate) => candidate.wave === wave)!.breakdown?.parts;
    expect(row.runtimeParts && Object.fromEntries(row.runtimeParts.map(({ part, ms }) => [part, ms]))).toEqual(parts === undefined ? null : Object.fromEntries(Object.entries(parts).map(([part, { ms }]) => [part, ms])));

    const { title: _title, rounds: roundCount, ...task } = insights.tasks.find((candidate) => candidate.wave === wave)!;
    const time = insights.taskTimes.find((candidate) => candidate.wave === wave)!;
    expect(figures.tasks.filter((candidate) => candidate.wave === wave)).toEqual([{ ...task, ...time, roundCount, task: taskId(wave, "a"), role: "coder", state: wave === COVERED ? "done" : "cancelled" }]);

    const table = await callAction("waves.table", { wave });
    expect(table.rows.length).toBeGreaterThan(0);
    const agents = figures.agents.filter((agent) => agent.wave === wave);
    const asTableRows = agents.map(({ wave: _wave, agent, task: _task, startedAt: _startedAt, launches: _launches, launchChars: _launchChars, figures: agentFigures, reviewer, ...rest }) => ({
      ...rest,
      id: agent,
      figures: agentFigures && { ...agentFigures, tools: Object.fromEntries(agentFigures.tools.map(({ tool, ...use }) => [tool, use])) },
      ...(reviewer && { reviewer: { ...reviewer, findings: Object.fromEntries(reviewer.findings.map(({ severity, count }) => [severity, count])) } }),
    }));
    expect(asTableRows as object[]).toEqual(table.rows.map(({ name: _name, ...tableRow }) => tableRow));
  }

  const [covered, uncovered] = [COVERED, UNCOVERED].map((wave) => figures.waves.find((row) => row.wave === wave)!);
  expect(covered).toMatchObject({ stage: "merged", isCovered: true, launchRelease: RELEASE, beganAt: at(10, 0), endedAt: at(10, 50) });
  expect(covered.flow.longestChain).toEqual({ keys: ["a"], ms: 900_000, codingMs: 600_000, notCodingMs: [{ state: "reviewing", ms: 240_000 }, { state: "gates", ms: 60_000 }] });
  expect(uncovered).toMatchObject({ stage: "cancelled", isCovered: false, launchRelease: null, mergedAt: null, runtimeParts: null, agentMs: null, cost: null, wakeUps: null });
  expect(figures.tasks.find((task) => task.wave === UNCOVERED)).toMatchObject({ durationMs: null, cost: null, queuedMs: null, modelMs: null, toolsMs: null, testsMs: null, reviewMs: null });

  const launchesOf = (id: string) => figures.agents.filter(({ agent }) => agent === id).map(({ task, launches, launchChars }) => ({ task, launches, chars: launchChars && Object.fromEntries(launchChars.map(({ part, chars }) => [part, chars])) }));
  expect(launchesOf(`coder:${taskId(COVERED, "a")}`)).toEqual([{ task: taskId(COVERED, "a"), launches: 1, chars: { systemPrompt: `${TEXT} system prompt`.length, brief: `${TEXT} brief`.length, map: 0, contracts: 0, other: 0 } }]);
  expect(launchesOf(`coder:${taskId(UNCOVERED, "a")}`)).toEqual([{ task: taskId(UNCOVERED, "a"), launches: null, chars: null }]);
  expect(figures.reviews.filter(({ wave }) => wave === COVERED).map(({ task, scope, findings }) => ({ task, scope, findings }))).toEqual([
    { task: taskId(COVERED, "a"), scope: null, findings: [{ severity: "high", count: 1 }] },
    { task: null, scope: "whole", findings: [{ severity: "high", count: 1 }] },
  ]);
});

test("ids are unique and the same in a second export with more waves and gate runs", async () => {
  await finishedWave(COVERED, 10, true);
  // Two runs that differ in one time alone.
  await recordGate({ ...NO_SCOPE, queuedAt: at(11, 0), startedAt: at(11, 1), endedAt: at(11, 2) }, 0);
  await recordGate({ ...NO_SCOPE, queuedAt: at(11, 0), startedAt: at(11, 1), endedAt: at(11, 3) }, 0);
  const first = await callAction("figures.export");
  await finishedWave(LATER, 8, true);
  const second = await callAction("figures.export");

  const ids = ({ reviews, gates }: typeof first) => [...reviews, ...gates].map(({ id }) => id);
  expect(ids(first)).toHaveLength(5);
  expect(ids(second)).toHaveLength(8);
  expect(new Set(ids(second)).size).toBe(8);
  expect(second.reviews).toEqual(expect.arrayContaining(first.reviews));
  expect(second.gates).toEqual(expect.arrayContaining(first.gates));
});

test("from keeps the waves ended at or after it with all their rows, and the gate runs by their own end", async () => {
  await finishedWave(COVERED, 10, true);
  await finishedWave(LATER, 12, true);
  // Of the earlier wave, ended after `from`.
  await recordGate({ wave: COVERED, plan: PLAN, task: "a", queuedAt: at(13, 0), startedAt: at(13, 1), endedAt: at(13, 2) }, 0);

  const all = await callAction("figures.export");
  // The wave's end itself; its own gate run ended before it.
  const recent = await callAction("figures.export", { from: at(12, 50) });
  const ofLater = <Row extends { wave: string | null }>(rows: Row[]) => rows.filter(({ wave }) => wave === LATER);
  expect(recent.waves).toEqual(ofLater(all.waves));
  expect(recent.tasks).toEqual(ofLater(all.tasks));
  expect(recent.agents).toEqual(ofLater(all.agents));
  expect(recent.reviews).toEqual(ofLater(all.reviews));
  expect([recent.waves, recent.tasks, recent.agents, recent.reviews].map((rows) => rows.length)).toEqual([1, 1, 4, 2]);
  expect(recent.gates.map(({ wave, task, endedAt }) => ({ wave, task, endedAt }))).toEqual([{ wave: COVERED, task: taskId(COVERED, "a"), endedAt: at(13, 2) }]);

  expect(await callAction("figures.export", { from: at(23, 0) })).toMatchObject({ waves: [], tasks: [], agents: [], reviews: [], gates: [] });
  await expect(callAction("figures.export", { from: "yesterday" })).rejects.toMatchObject({ code: "invalid" });
});

test("a workspace's reviews are rows with model, cost and new findings only, and from leaves out the older ones", async () => {
  const workspace = uuid(4);
  const finding = (id: string) => ({ id, file: "a.ts", line: 1, severity: "high" as const, claim: `${TEXT} claim`, failing_scenario: null, fix: null });
  const review = { status: "ok" as const, agent: REVIEWER, usage: USAGE, wallMs: 60_000, tree: "t", base: "b", release: null };
  await appendWorkspaceReview(workspace, { ...review, at: at(10, 0), session: "first", verdict: "rejected", findings: [finding("one")], earlier: [] });
  const settled = [{ finding: "one", is_settled: false, reason: `${TEXT} reason` }];
  await appendWorkspaceReview(workspace, { ...review, at: at(12, 0), session: "second", verdict: "rejected", findings: [finding("two"), finding("one")], earlier: settled });

  const { workspaceReviews } = await callAction("figures.export");
  const row = { workspace, verdict: "rejected", status: "ok", ...REVIEWER, findings: [{ severity: "high", count: 1 }], usage: USAGE, wallMs: 60_000 };
  expect(workspaceReviews).toEqual([
    { ...row, id: "first", session: "first", at: at(10, 0) },
    { ...row, id: "second", session: "second", at: at(12, 0) },
  ] as typeof workspaceReviews);
  expect((await callAction("figures.export", { from: at(12, 0) })).workspaceReviews).toEqual([workspaceReviews[1]!]);
  expect(JSON.stringify(workspaceReviews)).not.toContain(TEXT);
});

test("a killed gate run and one in a broken environment are aborted, not failed", async () => {
  const exits = [0, 1, KILLED_EXIT, INFRA_EXIT];
  for (const [minute, exit] of exits.entries()) await recordGate({ ...NO_SCOPE, queuedAt: at(10, minute), startedAt: at(11, minute), endedAt: at(12, minute) }, exit);
  const { gates } = await callAction("figures.export");
  expect(gates.map(({ outcome }) => outcome)).toEqual(["passed", "failed", "aborted", "aborted"]);
  expect(gates[0]).toMatchObject({ queueMs: 3_600_000, runMs: 3_600_000, merges: null });
});

test("no title, name, finding, report or prompt of the records is in the answer", async () => {
  await finishedWave(COVERED, 10, true);
  await finishedWave(UNCOVERED, 12, false);
  const figures = await callAction("figures.export");
  expect(figures.waves).toHaveLength(2);
  expect(JSON.stringify(figures)).not.toContain(TEXT);
});

test("messages are rows with roles, tasks, delivery and answer; from repeats those still open or answered since", async () => {
  await finishedWave(COVERED, 10, true);
  const [question, answer, lost, early] = ["question", "answer", "lost", "early"].map((name) => derivedMessageId(name)) as [MessageTrace["id"], MessageTrace["id"], MessageTrace["id"], MessageTrace["id"]];
  const coder = `post:coder/${COVERED}/a` as const;
  const reviewer = "reviewer-session" as MessageTrace["from"];
  const wavePool = { pool: `wave/${COVERED}`, question: null, outcome: "delivered" as const };
  const traces: MessageTrace[] = [
    { ...wavePool, id: early, kind: "message", from: coder, to: reviewer, at: at(9, 0), settledAt: at(9, 1) },
    { ...wavePool, id: question, kind: "question", from: reviewer, to: coder, at: at(10, 0), settledAt: at(10, 1) },
    { ...wavePool, id: answer, kind: "answer", from: coder, to: reviewer, at: at(12, 0), settledAt: at(12, 0), question },
    { id: lost, kind: "message", pool: `orchestrator/${COVERED}`, from: `post:supervisor/orchestrator/${COVERED}`, to: `post:orchestrator/${COVERED}`, at: at(9, 0), question: null, outcome: null, settledAt: null },
  ];
  pointClientAt({ answer: async () => traces });

  const { messages } = await callAction("figures.export");
  const byId = new Map(messages.map((row) => [row.id as string, row]));
  expect(byId.get(question)).toEqual({
    id: question, kind: "question", pool: "wave", wave: COVERED, fromRole: "reviewer", toRole: "coder", fromTask: null, toTask: taskId(COVERED, "a"),
    sentAt: at(10, 0), settledAt: at(10, 1), outcome: "delivered", settleMs: 60_000, answeredAt: at(12, 0), answerMs: 7_200_000,
  });
  expect(byId.get(lost)).toMatchObject({ pool: "orchestrator", fromRole: "supervisor", toRole: "orchestrator", outcome: null, settleMs: null });
  const recent = await callAction("figures.export", { from: at(11, 0) });
  expect(recent.messages.map(({ id }) => id as string).sort()).toEqual([question, answer, lost].map(String).sort());
});
