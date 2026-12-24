/** The cores a check or probe books: the size as a table over recorded commands, and one booking by the facts of a factory home. */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { CommandFact, CoreBooking } from "../answers.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { runBooked } from "./core-budget.ts";
import { coreFiguresOf, MIN_COMMAND_RUNS, type RecordedUse, sizeOf } from "./core-sizes.ts";

const MACHINE = "this-machine";
const RUN_MS = 60_000;
const SUITE_CORES = 8;

type Run = { cores: number | null; booked?: number; use?: CommandFact["use"]; command?: string; machine?: string; endedMs?: number };

/** A run of a minute that used `cores`, null: not measured. */
function fact({ cores, booked, use = "probe", command = "tests", machine = MACHINE, endedMs = Date.now() }: Run): CommandFact {
  const startedAt = new Date(endedMs - RUN_MS).toISOString();
  const cpuUserMs = cores === null ? null : cores * RUN_MS;
  return {
    ...{ wave: null, plan: null, task: null, agent: null, machine, use, command, exit: 0, limited: true, startedAt },
    endedAt: new Date(endedMs).toISOString(),
    booking: booked === undefined ? null : { cores: booked, askedAt: startedAt, gotAt: startedAt },
    usage: { cpuUserMs, cpuSystemMs: cpuUserMs === null ? null : 0, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null },
  };
}

const runs = (count: number, run: Run): CommandFact[] => Array.from({ length: count }, () => fact(run));
const enough = (run: Run) => runs(MIN_COMMAND_RUNS, run);

describe("the size of the command `tests`", () => {
  const CASES: { name: string; facts: CommandFact[]; use?: RecordedUse; size: number }[] = [
    { name: "its 95th percentile, rounded up", facts: [1, 2, 3, 4, 5].map((cores) => fact({ cores: cores + 0.5, booked: 8 })), size: 6 },
    { name: "a rare peak does not count", facts: [...runs(40, { cores: 1.5, booked: 8 }), fact({ cores: 7, booked: 8 })], size: 2 },
    { name: "its own figure, not its use's", facts: [...enough({ cores: 1.5 }), ...runs(40, { cores: 6, command: "other" })], size: 2 },
    { name: "with too few runs its use's", facts: [...runs(MIN_COMMAND_RUNS - 1, { cores: 1 }), ...runs(40, { cores: 5.5, command: "other" })], size: 6 },
    { name: "with too few runs of the use the default", facts: runs(MIN_COMMAND_RUNS - 1, { cores: 1, command: "other" }), size: 4 },
    { name: "with enough runs of the use, of whatever commands, its use's", facts: [...runs(MIN_COMMAND_RUNS - 1, { cores: 1, command: "other" }), fact({ cores: 1 })], size: 1 },
    { name: "without records the default of a probe", facts: [], size: 4 },
    { name: "without records the default of a check", facts: [], use: "check", size: 2 },
    { name: "one core more when the runs used all they booked", facts: enough({ cores: 3.9, booked: 4 }), size: 5 },
    { name: "at most the cores of a suite", facts: enough({ cores: 8, booked: 8 }), size: SUITE_CORES },
    { name: "at least one core", facts: enough({ cores: 0 }), size: 1 },
    { name: "runs of another use do not count", facts: [...enough({ cores: 7, use: "check" }), ...enough({ cores: 7, use: "suite" })], size: 4 },
    { name: "runs of another machine do not count", facts: enough({ cores: 7, machine: "other-machine" }), size: 4 },
    { name: "runs that were not measured do not count", facts: enough({ cores: null }), size: 4 },
    { name: "older runs give way to the latest", facts: [...runs(50, { cores: 7, endedMs: Date.now() - 3_600_000 }), ...runs(50, { cores: 1.5 })], size: 2 },
  ];

  test.each(CASES)("$name", ({ facts, use = "probe", size }) => {
    expect(sizeOf(use, "tests", coreFiguresOf(facts, MACHINE), SUITE_CORES)).toBe(size);
  });
});

describe("a booking in a factory home", () => {
  const ENV_NAMES = ["PI_CODING_AGENT_DIR", "FACTORY_SLOT_HELD", "PI_SESSION_ID"];
  const savedEnv = { ...process.env };
  let agentDir: string;

  beforeEach(() => {
    agentDir = mkdtempSync(join(tmpdir(), "factory-sizes-"));
    for (const name of ENV_NAMES) delete process.env[name];
    process.env.PI_CODING_AGENT_DIR = agentDir;
    mkdirSync(join(agentDir, "factory"));
    writeFileSync(join(agentDir, "factory", "machine.yaml"), "cores: 16\nreserved: 0\n");
  });

  afterEach(() => {
    for (const name of ENV_NAMES) {
      if (savedEnv[name] === undefined) delete process.env[name];
      else process.env[name] = savedEnv[name];
    }
    rmSync(agentDir, { recursive: true, force: true });
  });

  test.each<{ name: string; argv: string[]; command?: string; recordedAs: string }>([
    { name: "by its given name", argv: ["true"], command: "unit tests", recordedAs: "unit tests" },
    { name: "by its first words", argv: ["echo", "tests", "more"], recordedAs: "echo tests" },
    { name: "by its first words after nested envs", argv: ["env", "TARGET=/a", "env", "TRUSTED=/b", "echo", "tests", "more"], recordedAs: "echo tests" },
    { name: "by its first words after env and its variables", argv: ["env", "URL=postgres://localhost:4711/x", "OTHER=", "echo", "tests", "more"], recordedAs: "echo tests" },
  ])("books the size the recorded runs show, $name", async ({ argv, command, recordedAs }) => {
    const waves = ["wave-a", null];
    const recorded = waves.flatMap((wave) => enough({ cores: 5.5, command: recordedAs }).map((run) => ({ ...run, wave })));
    const others = runs(40, { cores: 1, command: "other" });
    for (const { machine: _thisMachine, ...run } of [...recorded, ...others]) await recordRunFact({ fact: "command", ...run });

    const bookings: CoreBooking[] = [];
    await runBooked(argv, { use: "probe", by: "agent" }, { cwd: agentDir, command, browserGroup: join(agentDir, "browsers.slice"), onBooked: (booking) => bookings.push(booking) });
    expect(bookings.map(({ cores }) => cores)).toEqual([6]);
  });
});
