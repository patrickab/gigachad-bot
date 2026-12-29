/** The gate runner: verdicts, reruns and facts with a faked `exec`, the worktree's handling with real commands. */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { restoreEnv, until } from "../base/base-test-kit.ts";
import { factoryHome } from "../base/home.ts";
import { setMachine } from "./core-test-kit.ts";
import { failingTests, runGates, testSelection, type GateRecord, type GateTree } from "./gates.ts";
import { readRunFacts, recordRunFact } from "../base/run-facts.ts";
import { type CommandResult, runCommand } from "../base/run.ts";
import { type CoreRequest, isWaitingForCores, runBooked } from "../pool/core-budget.ts";
import { MIN_COMMAND_RUNS } from "../pool/core-sizes.ts";

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function result(exitCode: number | null, output = "", over: Partial<CommandResult> = {}): CommandResult {
  return { exitCode, killed: false, timedOut: false, durationMs: 5, stdout: "", stdoutTruncated: false, output, ...over };
}

/** The bookings that hold cores now. */
function heldBookings(): CoreRequest[] {
  const dir = join(factoryHome(), "core-budget", "bookings");
  const bookings = readdirSync(dir).map((name) => JSON.parse(readFileSync(join(dir, name), "utf8")) as CoreRequest & { gotAt: string | null });
  return bookings.filter(({ gotAt }) => gotAt !== null);
}

/** The last output line of a step that reran tests itself, as `factory/gates.sh` prints it. */
const rerunsTrailer = (flaky: string[], reran: string[]) => `gate-reruns: ${JSON.stringify({ flaky, reran })}`;

/** A gate run of no wave: its fact lands outside every wave's facts. */
const NO_RECORD: GateRecord = { kind: "task", wave: null, plan: null, task: null };

/** A tree whose steps answer `results[argv[0]]` in turn, the runs of each counted in `runs`. */
function fakeTree(results: Record<string, CommandResult[]>, over: Partial<GateTree> = {}): GateTree & { runs: Record<string, number> } {
  const runs: Record<string, number> = {};
  const exec = async (argv: string[]) => {
    const name = argv[0];
    const count = runs[name] ?? 0;
    runs[name] = count + 1;
    const answers = results[name];
    return answers[Math.min(count, answers.length - 1)];
  };
  return { runs, root: "/tree", exec, cleanup: async () => result(0), recordAs: NO_RECORD, gatesQueue: [], stop: () => false, ...over };
}

describe("failingTests", () => {
  test("reads bun, jest, go and pytest failures, without timings or repeats; nothing it can read: no names", () => {
    const output = ["(pass) a > ok [1ms]", "(fail) a > b [12.50ms]", "  ✕ adds (3 ms)", "--- FAIL: TestX (0.01s)", "FAILED tests/t.py::test_y - boom", "(fail) a > b [1ms]"].join("\n");
    expect(failingTests(output)).toEqual(["a > b", "adds", "TestX", "tests/t.py::test_y"]);
    expect(failingTests("Error: something broke\n")).toEqual([]);
  });
});

describe("the gate fact", () => {
  test("a gate run leaves one fact: its kind, each step's time and exit, the tests its outputs count, the flaky names", async () => {
    const wave = crypto.randomUUID();
    const bunSummary = " 11 pass\n 1 fail\nRan 12 tests across 3 files. [1.20s]\n";
    const tree = fakeTree(
      {
        types: [result(0, "ok")],
        unit: [result(1, "(fail) slow > under load [9ms]\n"), result(0, " 12 pass\n 0 fail\nRan 12 tests across 3 files.\n")],
        suite: [result(1, `${bunSummary}`), result(2, "Tests: 2 failed, 8 passed, 10 total\n")],
      },
      { recordAs: { kind: "landing", wave, plan: "plan-a", task: null } },
    );
    await runGates([["types"], ["unit"], ["suite"], ["never"]], tree);
    const { gates } = await readRunFacts({ wave });
    expect(gates).toHaveLength(1);
    const [fact] = gates;
    expect(fact).toMatchObject({
      kind: "landing",
      wave,
      plan: "plan-a",
      task: null,
      steps: [
        { name: "types", durationMs: 5, exit: 0 },
        { name: "unit", durationMs: 10, exit: 0 },
        { name: "suite", durationMs: 10, exit: 2 },
      ],
      passed: false,
      tests: { run: 22, failed: 2 },
      flaky: ["slow > under load"],
    });
    expect(fact.queuedAt <= fact.startedAt && fact.startedAt <= fact.endedAt).toBe(true);
  });

  test("records a killed step as killed, also when its command answered the signal with an exit code", async () => {
    const wave = crypto.randomUUID();
    await runGates([["suite"]], fakeTree({ suite: [result(143, "", { killed: true })] }, { recordAs: { ...NO_RECORD, wave } }));
    expect((await readRunFacts({ wave })).gates[0].steps).toEqual([{ name: "suite", durationMs: 5, exit: -1 }]);
  });
});

describe("the command facts of a gate run", () => {
  const savedEnv = { ...process.env };
  /** A factory home of the test's own: a check books 2 cores, a probe and a suite all 4, so the machine's real browsers count nothing. */
  beforeEach(() => {
    const agentDir = mkdtempSync(join(tmpdir(), "factory-gates-home-"));
    dirs.push(agentDir);
    setMachine({ cores: 4, reserved: 0, suiteCores: 4 }, agentDir);
    process.env.PI_CODING_AGENT_DIR = agentDir;
    delete process.env.FACTORY_SLOT_HELD;
    delete process.env.FACTORY_TEST_JOBS;
  });
  afterEach(() => restoreEnv(savedEnv));

  /** Runs `body` while a probe holds so many cores that no other probe may start. */
  const whileProbeHeld = (body: () => Promise<void>) =>
    runBooked(["holder"], { use: "probe", by: "agent" }, { cwd: tmpdir(), exec: async () => (await body(), result(0)) });

  const steps = [["sh", "-c", "echo types"], ["sh", "-c", "[ -e ran ] || { touch ran; exit 1; }"]];
  function recordedTree(): GateTree & { recordAs: { wave: string } } {
    const root = mkdtempSync(join(tmpdir(), "factory-gates-"));
    dirs.push(root);
    const recordAs = { kind: "task" as const, wave: crypto.randomUUID(), plan: "plan-a", task: "task-a" };
    return { root, exec: runCommand, cleanup: runCommand, recordAs, gatesQueue: [steps[0]], stop: () => false };
  }

  test("one per step run, a flaky step's rerun included, for the gate's subject", async () => {
    const tree = recordedTree();
    expect((await runGates(steps, tree)).verdict).toBe("flaky");
    const { commands, gates } = await readRunFacts({ wave: tree.recordAs.wave });
    const [check, probe] = steps.map((step) => step.join(" "));
    expect(commands.map(({ use, command, exit }) => ({ use, command, exit }))).toEqual([
      { use: "check", command: check, exit: 0 },
      { use: "probe", command: probe, exit: 1 },
      { use: "probe", command: probe, exit: 0 },
    ]);
    for (const { wave, plan, task } of commands) expect({ wave, plan, task }).toEqual({ wave: tree.recordAs.wave, plan: "plan-a", task: "task-a" });
    expect(gates.map((gate) => gate.steps.map((step) => step.name))).toEqual([[check, probe]]);
  });

  test.each<[GateRecord["kind"], CoreRequest, CoreRequest, number | undefined]>([
    ["task", { use: "check", by: "agent" }, { use: "probe", by: "agent" }, undefined],
    ["merge", { use: "check", by: "merge" }, { use: "probe", by: "merge" }, undefined],
    ["landing", { use: "check", by: "merge" }, { use: "suite", by: "merge" }, undefined],
    ["plan", { use: "check", by: "merge" }, { use: "suite", by: "merge" }, undefined],
    ["proof", { use: "check", by: "merge" }, { use: "suite", by: "merge" }, undefined],
    ["merge", { use: "check", by: "merge" }, { use: "probe", by: "merge" }, 2],
    ["landing", { use: "check", by: "merge" }, { use: "suite", by: "merge" }, 2],
  ])("a gate run of kind %s books a step of the gates queue as %o, another as %o (merges in its batch: %p)", async (kind, check, other, merges) => {
    const wave = crypto.randomUUID();
    const held: CoreRequest[] = [];
    const exec = async () => {
      held.push(...heldBookings().map(({ use, by }) => ({ use, by })));
      return result(0);
    };
    await runGates([["types"], ["tests"]], fakeTree({}, { exec, gatesQueue: [["types"]], recordAs: { kind, wave, plan: null, task: null, merges } }));
    expect(held).toEqual([check, other]);
    const { commands, gates } = await readRunFacts({ wave });
    expect(gates.map((gate) => gate.kind)).toEqual([merges === undefined ? kind : "merge_batch"]);
    const booked = (use: CoreRequest["use"], cores: number) => ({ use, booking: { cores, askedAt: expect.any(String), gotAt: expect.any(String) } });
    expect(commands.map(({ use, booking }) => ({ use, booking }))).toEqual([booked(check.use, 2), booked(other.use, 4)]);
  });

  test.each<[string, string[][], CoreRequest["use"]]>([
    ["a check", [["tests"]], "check"],
    ["a probe", [], "probe"],
  ])("%s with own tests and without books each by the runs of its own kind", async (_name, gatesQueue, use) => {
    const agentDir = process.env.PI_CODING_AGENT_DIR!;
    setMachine({ cores: 8, reserved: 0, suiteCores: 8 }, agentDir);
    const commandOf = async (ownTests: boolean) => {
      const wave = crypto.randomUUID();
      const recordAs = { ...NO_RECORD, kind: "merge" as const, wave };
      await runGates([["tests"]], fakeTree({ tests: [result(0)], git: [result(0)] }, { base: async () => "base", ownTests, gatesQueue, recordAs }));
      return (await readRunFacts({ wave })).commands[0];
    };
    const [own, full] = [await commandOf(true), await commandOf(false)];
    expect([own, full].map((fact) => ({ use: fact.use, command: fact.command }))).toEqual([
      { use, command: "FACTORY_OWN_TESTS=1 tests" },
      { use, command: "tests" },
    ]);

    const runMs = 60_000;
    const endedAt = new Date().toISOString();
    const startedAt = new Date(Date.parse(endedAt) - runMs).toISOString();
    for (const [fact, cores] of [[own, 1], [full, 6]] as const) {
      const usage = { ...fact.usage, cpuUserMs: cores * runMs, cpuSystemMs: 0 };
      for (let run = 0; run < MIN_COMMAND_RUNS; run++) await recordRunFact({ ...fact, fact: "command", booking: null, startedAt, endedAt, usage });
    }
    // The bookings above kept figures of a store without these runs.
    rmSync(join(agentDir, "factory", "core-budget", "sizes.json"));
    expect([(await commandOf(true)).booking?.cores, (await commandOf(false)).booking?.cores]).toEqual([1, 6]);
  });

  test("a check sees the held mark and its cores as test jobs", async () => {
    const check = ["sh", "-c", '[ "$FACTORY_SLOT_HELD $FACTORY_TEST_JOBS" = "1 2" ]'];
    expect((await runGates([check], { ...recordedTree(), gatesQueue: [check] })).verdict).toBe("passed");
  });

  test("the gate starts when its first step holds its cores, not while that step waits", async () => {
    const tree = recordedTree();
    let gate: ReturnType<typeof runGates> | null = null;
    let releasedAt = "";
    await whileProbeHeld(async () => {
      gate = runGates([["true"]], tree);
      await until(() => isWaitingForCores([process.pid]));
      releasedAt = new Date().toISOString();
    });
    await gate;
    const { commands, gates } = await readRunFacts({ wave: tree.recordAs.wave });
    expect(gates[0].queuedAt <= releasedAt && releasedAt <= gates[0].startedAt).toBe(true);
    expect(gates[0].startedAt).toBe(commands[0].booking!.gotAt);
  });

  test("inside a booked command a gate run books and measures nothing, and starts when its first command does", async () => {
    const tree = recordedTree();
    await whileProbeHeld(async () => {
      process.env.FACTORY_SLOT_HELD = "1";
      const run = await runGates([["sleep", "0.05"]], tree);
      expect(run.verdict).toBe("passed");
      expect(heldBookings()).toHaveLength(1);
    });
    const { commands, gates } = await readRunFacts({ wave: tree.recordAs.wave });
    expect(commands).toEqual([]);
    expect(gates).toHaveLength(1);
    expect(gates[0].startedAt < gates[0].endedAt).toBe(true);
  });

  test("a stop while the step waits for cores ends the gate without running it", async () => {
    let isStopped = false;
    const tree = fakeTree({ t: [result(0)] }, { stop: () => isStopped });
    await whileProbeHeld(async () => {
      const gate = runGates([["t"]], tree);
      await until(() => isWaitingForCores([process.pid]));
      isStopped = true;
      expect(await gate).toMatchObject({ verdict: "failed", steps: [{ exitCode: null, killed: true }] });
    });
    expect(tree.runs.t).toBeUndefined();
  });
});

describe("testSelection", () => {
  test.each([
    ["a count line", "ok\nfactory-tests: 12/103\ndone", { selected: 12, total: 103 }],
    ["an all line keeps its reason", "factory-tests: all bun.lock changed", { all: "bun.lock changed" }],
    ["the last of several wins", "factory-tests: all first\nfactory-tests: 3/9\r\nfactory-tests: 4/9 extra", { selected: 3, total: 9 }],
    ["malformed lines are ignored", "factory-tests: 3\nfactory-tests: all \nfactory-tests:  1/2\nfactory-tests: -1/2\nFactory-tests: 1/2", null],
    ["mid-line text is ignored", "run factory-tests: 1/2\n  factory-tests: 1/2", null],
    ["selected above total is ignored", "factory-tests: 1/5\nfactory-tests: 6/5", { selected: 1, total: 5 }],
    ["no line", "all good", null],
  ] as const)("%s", (_name, output, expected) => {
    expect(testSelection(output)).toEqual(expected);
  });
});

describe("runGates", () => {
  const reranItself = `(fail) x\n${rerunsTrailer([], ["src/b.test.ts"])}\n`;
  test.each([
    ["passes once", [result(0)], { verdict: "passed", runs: 1, exitCode: 0, flaky: undefined }],
    ["fails then passes: flaky with the failing test names", [result(1, "(fail) slow > under load [9ms]\n"), result(0, "all good")], { verdict: "flaky", runs: 2, exitCode: 0, flaky: ["slow > under load"] }],
    ["passes with a flaky trailer: once, flaky with the marked names", [result(0, `ok\n${rerunsTrailer(["src/a.test.ts"], [])}\n`)], { verdict: "flaky", runs: 1, exitCode: 0, flaky: ["src/a.test.ts"] }],
    ["fails twice", [result(1, "first"), result(2, "second")], { verdict: "failed", runs: 2, exitCode: 2, flaky: undefined }],
    ["exits 75: infra, no rerun", [result(75), result(0)], { verdict: "infra", runs: 1, exitCode: 75, flaky: undefined }],
    ["killed: no rerun", [result(null, "", { killed: true }), result(0)], { verdict: "failed", runs: 1, exitCode: null, flaky: undefined }],
    ["timed out: no rerun", [result(null, "", { killed: true, timedOut: true }), result(0)], { verdict: "failed", runs: 1, exitCode: null, flaky: undefined }],
    ["reran its own failures: not run again", [result(1, reranItself), result(0)], { verdict: "failed", runs: 1, exitCode: 1, flaky: undefined }],
  ] as const)("a step that %s", async (_name, answers, expected) => {
    const tree = fakeTree({ t: [...answers] });
    const run = await runGates([["t"]], tree);
    const actual: object = { verdict: run.verdict, runs: tree.runs.t, exitCode: run.steps[0].exitCode, flaky: run.steps[0].flaky };
    expect(actual).toEqual(expected);
    expect(run.failing === null).toBe(expected.verdict === "passed" || expected.verdict === "flaky");
  });

  test("a rerun step takes the time of both runs; the failing step carries its whole last output", async () => {
    const long = "x".repeat(10_000);
    const run = await runGates([["t"]], fakeTree({ t: [result(1), result(1, long)] }));
    expect(run.steps[0].durationMs).toBe(10);
    expect(run.failing?.output).toBe(long);
    expect(run.failing!.outputTail.length).toBeLessThan(long.length);
  });

  test("a task gate step keeps the selection of its whole output, the verdict stays the exit code's and the trailer keeps its meaning", async () => {
    const output = `factory-tests: 2/7\n${"x".repeat(10_000)}\n${rerunsTrailer(["src/a.test.ts"], [])}\n`;
    const taskRun = await runGates([["t"]], fakeTree({ t: [result(1, output)] }, { base: async () => "base" }));
    expect({ verdict: taskRun.verdict, selection: taskRun.steps[0].selection }).toEqual({ verdict: "failed", selection: { selected: 2, total: 7 } });
    const flakyRun = await runGates([["t"]], fakeTree({ t: [result(0, output)] }, { base: async () => "base" }));
    expect({ verdict: flakyRun.verdict, flaky: flakyRun.steps[0].flaky }).toEqual({ verdict: "flaky", flaky: ["src/a.test.ts"] });
    const mergeGatesRun = await runGates([["t"]], fakeTree({ t: [result(0, output)] }));
    expect(mergeGatesRun.steps[0].selection).toBeUndefined();
  });

  test("no rerun when stop says so", async () => {
    const tree = fakeTree({ t: [result(1), result(0)] });
    tree.stop = () => tree.runs.t === 1;
    expect((await runGates([["t"]], tree)).verdict).toBe("failed");
    expect(tree.runs.t).toBe(1);
  });

  test("stops at the first failing step", async () => {
    const tree = fakeTree({ a: [result(0)], b: [result(2, "boom")], c: [result(0)] });
    const run = await runGates([["a"], ["b"], ["c"]], tree);
    expect(run.steps.map((step) => step.argv[0])).toEqual(["a", "b"]);
    expect(run.failing?.argv).toEqual(["b"]);
    expect(tree.runs.c).toBeUndefined();
  });

  test("an empty root is a caller error", async () => {
    await expect(runGates([["t"]], fakeTree({ t: [result(0)] }, { root: "" }))).rejects.toThrow();
  });
});

describe("runGates on a real tree", () => {
  const gitIn = (cwd: string, ...args: string[]) => execFileSync("git", args, { cwd, encoding: "utf8" }).trim();

  /** A repo with `b.txt` committed. */
  function repo(): string {
    const root = mkdtempSync(join(tmpdir(), "factory-gates-"));
    dirs.push(root);
    gitIn(root, "init", "--quiet", "--initial-branch=main");
    gitIn(root, "config", "user.email", "t@t");
    gitIn(root, "config", "user.name", "t");
    writeFileSync(join(root, "b.txt"), "b\n");
    gitIn(root, "add", ".");
    gitIn(root, "commit", "--quiet", "-m", "base");
    return root;
  }

  function realTree(root: string, over: Partial<GateTree> = {}): GateTree {
    return { root, exec: runCommand, cleanup: runCommand, recordAs: NO_RECORD, gatesQueue: [], stop: () => false, ...over };
  }

  test("clean removes the gates' untracked output, also of a failing step", async () => {
    const root = repo();
    const run = await runGates([["sh", "-c", "touch out.txt; exit 3"]], realTree(root, { clean: true }));
    expect(run.verdict).toBe("failed");
    expect(existsSync(join(root, "out.txt"))).toBe(false);
    expect(existsSync(join(root, "b.txt"))).toBe(true);
  });

  /** Runs one step that copies its `FACTORY_BASE` and `FACTORY_CHANGED` (path and content) to a file outside `root`. */
  async function stepEnv(root: string, over: Partial<GateTree>) {
    const out = mkdtempSync(join(tmpdir(), "factory-gates-env-"));
    dirs.push(out);
    const script = `echo "\${FACTORY_BASE-unset}" > ${out}/base; echo "\${FACTORY_CHANGED-unset}" > ${out}/path; cp "\${FACTORY_CHANGED:-/dev/null}" ${out}/changed`;
    const run = await runGates([["sh", "-c", script]], realTree(root, over));
    const read = (name: string) => readFileSync(join(out, name), "utf8");
    return { verdict: run.verdict, base: read("base").trim(), path: read("path").trim(), changed: read("changed") };
  }

  test("a task gate step gets its base and the sorted file of every path that differs from it, outside the worktree", async () => {
    const root = repo();
    for (const name of ["committed", "staged", "unstaged", "deleted", "renamed"]) writeFileSync(join(root, `${name}.txt`), `${name}\n`);
    writeFileSync(join(root, ".gitignore"), "ignored.txt\n");
    gitIn(root, "add", ".");
    gitIn(root, "commit", "--quiet", "-m", "files");
    const base = gitIn(root, "rev-parse", "HEAD");
    writeFileSync(join(root, "committed.txt"), "changed\n");
    gitIn(root, "commit", "--quiet", "-am", "change");
    writeFileSync(join(root, "staged.txt"), "changed\n");
    gitIn(root, "add", "staged.txt");
    writeFileSync(join(root, "unstaged.txt"), "changed\n");
    unlinkSync(join(root, "deleted.txt"));
    renameSync(join(root, "renamed.txt"), join(root, "moved.txt"));
    mkdirSync(join(root, "dir"));
    writeFileSync(join(root, "dir", "untracked.txt"), "new\n");
    writeFileSync(join(root, "ignored.txt"), "ignored\n");

    const env = await stepEnv(root, { base: async () => "HEAD~1" });
    expect(env.verdict).toBe("passed");
    expect(env.base).toBe(base);
    expect(env.changed).toBe(["committed.txt", "deleted.txt", "dir/untracked.txt", "moved.txt", "renamed.txt", "staged.txt", "unstaged.txt", ""].join("\n"));
    expect(env.path.startsWith(root)).toBe(false);
    expect(existsSync(env.path)).toBe(false);
  });

  test.each([
    ["an unresolvable base", { base: async () => "0".repeat(40) }],
    ["no base", {}],
  ])("%s: the step runs and passes without FACTORY_BASE and FACTORY_CHANGED", async (_name, over) => {
    expect(await stepEnv(repo(), over)).toEqual({ verdict: "passed", base: "unset", path: "unset", changed: "" });
  });
});
