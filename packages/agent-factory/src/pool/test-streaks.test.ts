/** Which streaks of test runs are reported, as a table over recorded commands. */
import { describe, expect, test } from "bun:test";
import type { CommandFact } from "../answers.ts";
import { SLOW_RUN_MS, stuckTestKey, stuckTests } from "./test-streaks.ts";

const SLOW_MS = SLOW_RUN_MS + 1000;
const FAST_MS = SLOW_RUN_MS;

type Run = { task?: string | null; test?: string | null; outcome?: "passed" | "failed"; durationMs?: number };

/** The facts of `runs`, one after the other. */
function facts(...runs: Run[]): CommandFact[] {
  return runs.map(({ task = "t1", test = "a.test.ts", outcome = "failed", durationMs = SLOW_MS }, index) => {
    const startedMs = Date.UTC(2026, 0, 1, index);
    return {
      ...{ wave: null, plan: null, task, agent: null, machine: "m", use: "check", command: "tests", booking: null, exit: 1, limited: true },
      startedAt: new Date(startedMs).toISOString(),
      endedAt: new Date(startedMs + durationMs).toISOString(),
      usage: { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null },
      ...(test === null ? {} : { tests: [{ name: test, outcome }] }),
    };
  });
}

const slow = (count: number, run: Run = {}): Run[] => Array.from({ length: count }, () => run);

/** What is reported, as `task test runs`. */
const reported = (commands: CommandFact[]) => stuckTests(commands).map(({ task, test, runs }) => `${task} ${test} ${runs}`);

describe("stuck tests", () => {
  test.each<[string, Run[], string[]]>([
    ["the third slow failure", slow(3), ["t1 a.test.ts 3"]],
    ["the second slow failure", slow(2), []],
    ["fast failures", slow(3, { durationMs: FAST_MS }), []],
    ["a pass starts again", [...slow(3), { outcome: "passed" }, ...slow(2)], []],
    ["a fast failure starts again", [...slow(2), { durationMs: FAST_MS }, ...slow(2)], []],
    ["a file and a case of it", [...slow(2), ...slow(2, { test: "a.test.ts::case" })], []],
    ["two tasks", [...slow(3), ...slow(2, { task: "t2" })], ["t1 a.test.ts 3"]],
    ["facts without tests or task", [...slow(2), { test: null }, { task: null }, { test: null, durationMs: FAST_MS }], []],
  ])("%s", (_case, runs, expected) => {
    expect(reported(facts(...runs))).toEqual(expected);
  });

  test("a report keeps its values and key until the next is due", () => {
    const commands = facts(...slow(6));
    const [third] = stuckTests(commands.slice(0, 3));
    const [fifth] = stuckTests(commands.slice(0, 5).reverse());
    const [sixth] = stuckTests(commands);
    expect(third).toEqual({ task: "t1", test: "a.test.ts", runs: 3, spentMs: 3 * SLOW_MS, at: commands[2]!.endedAt });
    expect(fifth).toEqual(third!);
    expect(stuckTestKey(fifth!)).toBe(stuckTestKey(third!));
    expect(sixth!.runs).toBe(6);
    expect(stuckTestKey(sixth!)).not.toBe(stuckTestKey(third!));
  });
});
