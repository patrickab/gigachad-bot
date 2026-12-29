/** The `specifications` section of the `insights` answer (`insights-specs.ts`) over fixture waves and spec inputs. */
import { expect, test } from "bun:test";
import type { AgentType, WaveTableRow } from "../answers.ts";
import type { PlanSpecInputs } from "../base/run-facts.ts";
import { EMPTY_TABLE } from "../views/view-fixtures.ts";
import type { InsightWave } from "./insights.ts";
import { specificationsOf } from "./insights-specs.ts";
import { insightWave, runFacts } from "./insights-test-kit.ts";

const REPO = { sourceFiles: 10, sourceChars: 5000, map: { unexplored: 1, stale: 2, check: 3, current: 4 } };
const PLAN_INPUTS: PlanSpecInputs = {
  plan: "plan-a",
  at: "2025-01-01T09:00:00.000Z",
  repo: REPO,
  specifications: [
    { id: "spec-1", requirements: 3, textChars: 300, estimate: "S" },
    { id: "spec-2", requirements: 5, textChars: 500, estimate: null },
  ],
};

function row(role: AgentType, id: string, cost: number | null, laterRounds = 0): WaveTableRow {
  const coder = { outputBeforeFirstChange: null, linesChanged: null, linesPerThousandOutput: null, rounds: Array.from({ length: laterRounds }, (_, index) => ({ round: index + 2, trigger: "review" as const })) };
  return { role, name: id, id, tier: null, model: null, figures: null, wallMs: null, cost, coder };
}

/** A wave whose tasks each have one coder run and row; `tasks`: [key, state, cost, later rounds]. */
function wave(id: string, plan: string, specifications: string[], began: string, ended: string | null, tasks: [string, "done" | "pending", number | null, number][], extraRows: WaveTableRow[] = []): InsightWave {
  const rows = [...tasks.map(([key, , cost, laterRounds]) => row("coder", `coder:${id}-${key}`, cost, laterRounds)), ...extraRows];
  return insightWave(id, {
    plan,
    began,
    ended,
    table: { ...EMPTY_TABLE, rows },
    runs: tasks.map(([key]) => ({ id: `coder:${id}-${key}`, type: "coder", task: `${id}-${key}`, started: began, time: null, usage: null })),
    tasks: tasks.map(([key, state]) => ({ key, id: `${id}-${key}`, state, time: null })),
    specifications,
  });
}

test("specifications: counts, cost, duration and inputs per specification served by the scope's waves", () => {
  const waveOne = wave("w1", "plan-a", ["spec-1", "spec-2"], "2025-01-01T10:00:00.000Z", "2025-01-01T11:00:00.000Z", [["a", "done", 1, 2], ["b", "pending", null, 0]], [row("orchestrator", "orchestrator:w1", 0.5)]);
  const waveTwo = wave("w2", "plan-a", ["spec-2"], "2025-01-01T12:00:00.000Z", "2025-01-01T14:00:00.000Z", [["c", "done", 3, 0]]);
  const waveThree = wave("w3", "plan-b", ["spec-9"], "2025-01-01T12:00:00.000Z", null, [["d", "done", null, 1]]);

  const outcomes = specificationsOf([waveOne, waveTwo, waveThree], runFacts({ specInputs: [PLAN_INPUTS] }));

  expect(outcomes).toEqual([
    { plan: "plan-a", id: "spec-1", inputs: { at: PLAN_INPUTS.at, requirements: 3, textChars: 300, estimate: "S", repo: REPO }, waves: 1, tasks: 1, rounds: 3, cost: 1.5, durationMs: 3_600_000 },
    { plan: "plan-a", id: "spec-2", inputs: { at: PLAN_INPUTS.at, requirements: 5, textChars: 500, estimate: null, repo: REPO }, waves: 2, tasks: 2, rounds: 4, cost: 4.5, durationMs: 4 * 3_600_000 },
    { plan: "plan-b", id: "spec-9", inputs: null, waves: 1, tasks: 1, rounds: 2, cost: null, durationMs: null },
  ]);
});
