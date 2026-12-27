/** The `summary` section of the `insights` answer (`insights-summary.ts`): each rule over fixture waves around its threshold. */
import { expect, test } from "bun:test";
import type { AgentType, InsightTask, RoundTrigger, TaskTime, WaveTableRow } from "../answers.ts";
import type { InsightWave } from "./insights.ts";
import { summaryOf } from "./insights-summary.ts";
import type { ToolFailure } from "../agents/tool-failures.ts";

const AT = "2025-03-31T12:00:00.000Z";
const RECENT = "2025-03-30T09:00:00.000Z";
const BEFORE = "2025-03-10T09:00:00.000Z";
const TASKS_PER_WAVE = 5;

/** `cost`: dollars of the coder per task, `orchestrator` of the wave's orchestrator; every task has `causes` as its later rounds. */
type Made = { began: string; cost?: number | null; minutes?: number; causes?: RoundTrigger[]; orchestrator?: number | null; scout?: number; model?: string; failed?: number; queuedMs?: number };

function row(role: AgentType, id: string, cost: number | null, model: string, failedCalls: number): WaveTableRow {
  return { role, name: id, id, tier: null, model, figures: { failedCalls } as WaveTableRow["figures"], wallMs: null, cost };
}

function made(waves: Made[], failures: ToolFailure[] = []) {
  const tasks: InsightTask[] = [];
  const taskTimes: TaskTime[] = [];
  const insightWaves = waves.map(({ began, cost = 1, minutes = 2, causes = [], orchestrator = 0, scout, model = "p/one", failed = 0, queuedMs }, index): InsightWave => {
    const id = `w${index}`;
    const keys = Array.from({ length: TASKS_PER_WAVE }, (_, position) => `t${position}`);
    for (const key of keys) {
      tasks.push({ wave: id, key, title: key, durationMs: minutes * 60_000, cost, rounds: 1 });
      taskTimes.push({
        wave: id, key, queuedMs: queuedMs ?? null, modelMs: queuedMs === undefined ? null : 60_000, toolsMs: null, testsMs: queuedMs === undefined ? null : 0, reviewMs: null,
        rounds: (["start", ...causes] as RoundTrigger[]).map((cause, round) => ({ round: round + 1, cause, startedAt: null, endedAt: null, agentCpuMs: null, commandCpuMs: null, cost: cause === "start" ? null : 0.5, discarded: false })),
        discarded: { rounds: 0, agentCpuMs: 0, commandCpuMs: 0, cost: 0 },
      });
    }
    const rows = [...keys.map((key) => row("coder", `coder:${id}-${key}`, cost, "p/one", failed)), row("orchestrator", `orchestrator:${id}`, orchestrator, model, 0), ...(scout === undefined ? [] : [row("scout", `scout:${id}`, scout, "p/one", 0)])];
    return {
      id, tag: `tag/${id}`, plan: "plan", began, ended: began, runs: [], titles: {}, specifications: [], mergedAt: null, queued: { ms: 0, since: null }, mergeHold: { ms: 0, since: null }, reviews: [], rests: { phases: [], questions: [], isAtRest: true },
      table: { wave: id, tag: `tag/${id}`, plan: "plan", at: began, rows, byRole: {}, flow: { coders: null, longestChain: null, idleMs: 0 }, estimated: "note" },
      tasks: keys.map((key) => ({ key, id: `${id}-${key}`, state: "done", time: null })),
    };
  });
  return summaryOf(insightWaves, tasks, taskTimes, failures, AT);
}
const times = (count: number, wave: Made): Made[] => Array.from({ length: count }, () => wave);
const keysOf = (summary: ReturnType<typeof made>) => summary.findings.map(({ key, tone }) => `${key} ${tone}`);

test("an unchanged week has no findings and says it compared enough", () => {
  const summary = made([...times(5, { began: BEFORE }), ...times(5, { began: RECENT })]);

  expect(summary).toMatchObject({ recentTasks: 25, baselineTasks: 25, isTooSmall: false, findings: [], costliest: [] });
  expect(summary.days.map(({ day, costPerTask }) => [day, costPerTask])).toEqual([["2025-03-10", 1], ["2025-03-30", 1]]);
});

test("too few recent waves: no finding, however large the change", () => {
  const summary = made([...times(5, { began: BEFORE }), ...times(4, { began: RECENT, cost: 50 })]);

  expect(summary).toMatchObject({ isTooSmall: true, findings: [] });
});

test("without a baseline nothing is called better or worse", () => {
  const summary = made(times(5, { began: RECENT, cost: 50, causes: ["map"] }));

  expect(summary).toMatchObject({ isTooSmall: false, isBaselineTooSmall: true, findings: [] });
});

test("cost and time per task name the change, the figure before and the roles behind it", () => {
  const summary = made([...times(5, { began: BEFORE }), ...times(5, { began: RECENT, cost: 1.4, orchestrator: 1, minutes: 6 })]);

  expect(keysOf(summary)).toEqual(["costPerTask worse", "taskTime worse"]);
  expect(summary.findings[0]).toMatchObject({
    title: "A merged task costs $1.60, 60% more than before",
    detail: "Before: $1.00. Moved most by: coder +$0.40, orchestrator +$0.20.",
  });
  expect(summary.findings[0].waves[0]).toEqual({ wave: "w5", tag: "tag/w5", figure: "$8.00" });
  expect(summary.findings[1].title).toBe("A typical task takes 6.0 min, 3.0 times as long as before");
});

test("a cheaper week is an improvement and comes after the problems", () => {
  const summary = made([...times(5, { began: BEFORE, cost: 2 }), ...times(5, { began: RECENT, cost: 1, minutes: 6 })]);

  expect(keysOf(summary)).toEqual(["taskTime worse", "costPerTask better"]);
});

test("tasks sent back count per cause, with the recorded cost of those rounds", () => {
  const summary = made([...times(5, { began: BEFORE }), ...times(3, { began: RECENT }), ...times(2, { began: RECENT, causes: ["map", "map"] })]);

  expect(keysOf(summary)).toEqual(["sentBack:map worse"]);
  expect(summary.findings[0]).toMatchObject({
    title: "40% of tasks were sent back to update the repository map",
    detail: "Before: 0%. 20 of these rounds have a recorded cost: $10.00.",
  });
  expect(summary.findings[0].waves).toHaveLength(2);
});

test("a role's models are compared only with enough waves on each", () => {
  const dear = { began: RECENT, orchestrator: 10, model: "p/dear" };
  const cheap = { began: RECENT, orchestrator: 5, model: "p/cheap" };

  expect(made([...times(5, dear), ...times(5, cheap)]).findings.map(({ title }) => title)).toEqual(["The orchestrator costs $2.00 per task on dear, $1.00 on cheap"]);
  expect(keysOf(made([...times(5, dear), ...times(4, cheap)]))).toEqual([]);
});

test("waiting is a finding from a quarter of the measured time and says how many tasks were measured", () => {
  const summary = made([...times(4, { began: RECENT, queuedMs: 60_000 }), { began: RECENT }]);

  expect(keysOf(summary)).toEqual(["queued note"]);
  expect(summary.findings[0].title).toEndWith("is 50% of the time recorded in tasks");
  expect(summary.findings[0].detail).toEndWith("Measured for 20 of 25 tasks.");
  expect(keysOf(made(times(5, { began: RECENT, queuedMs: 10_000 })))).toEqual([]);
});

test("failed calls per agent are a finding once they doubled", () => {
  expect(keysOf(made([...times(5, { began: BEFORE, failed: 1 }), ...times(5, { began: RECENT, failed: 3 })]))).toEqual(["failedCalls:coder worse"]);
  expect(keysOf(made([...times(5, { began: BEFORE, failed: 2 }), ...times(5, { began: RECENT, failed: 3 })]))).toEqual([]);
});

test("failed calls name the role's failing tools of the recent span", () => {
  const failure = (tool: string, at: string, role = "coder", error = ""): ToolFailure => ({ at, role, agent: "a", tool, action: null, error });
  const failures = [failure("edit", RECENT), failure("bash", RECENT), failure("bash", RECENT), failure("write", BEFORE), failure("browser", RECENT, "reviewer"),
    ...Array.from({ length: 3 }, () => failure("read", RECENT, "coder", "ENOENT: no such file or directory, open 'a.ts'"))];
  const summary = made([...times(5, { began: BEFORE }), ...times(5, { began: RECENT, failed: 3 })], failures);

  expect(summary.findings[0].detail).toBe("Before: 0.0. Most of them: bash 2, edit 1.");
});

test("a wave far above the usual cost per task is listed with the role furthest above its usual", () => {
  const summary = made([...times(6, { began: RECENT }), { began: RECENT, orchestrator: 20 }]);

  expect(summary.costliest).toEqual([
    { wave: "w6", tag: "tag/w6", figure: "$5.00 per task, usual $1.00. 5 tasks, $25.00. Furthest above usual: orchestrator, $4.00 against $0.00" },
  ]);
});

test("unknown costs are neither free nor a finding", () => {
  const unknown = { cost: null, orchestrator: null };
  const recentUnknown = made([...times(5, { began: BEFORE }), ...times(5, { began: RECENT, ...unknown })]);

  expect(recentUnknown).toMatchObject({ findings: [], costliest: [] });
  expect(recentUnknown.days.map(({ costPerTask }) => costPerTask)).toEqual([1, null]);
  expect(keysOf(made([...times(5, { began: BEFORE, ...unknown }), ...times(5, { began: RECENT })]))).toEqual([]);
  expect(keysOf(made([...times(5, { began: BEFORE, cost: 0 }), ...times(5, { began: RECENT })]))).toEqual([]);
});

test("a role that ran only before is named as what moved the cost", () => {
  const withScout = { began: BEFORE, scout: 5 };

  expect(made([...times(5, withScout), ...times(5, { began: RECENT })]).findings[0].detail).toBe("Before: $2.00. Moved most by: scout -$1.00.");
});

test("the daily share counts what the findings call sent back, not a message", () => {
  const summary = made([{ began: BEFORE, causes: ["message"] }, { began: RECENT, causes: ["protected"] }]);

  expect(summary.days.map(({ sentBackShare }) => sentBackShare)).toEqual([0, 1]);
});
