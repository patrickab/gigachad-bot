/**
 * `runMeasured` with and without a systemd user manager; the tests of a reachable one are skipped where there is none.
 * In a gate run the test process has no `XDG_RUNTIME_DIR`: they run there too.
 * Works with `run-facts.ts` for the recorded fact, in a factory home of each test's own.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { CommandFact, MachineUsage } from "../answers.ts";
import { HEAVY_SLICE, isUserManagerReachable, ownControlGroup, sliceControlGroup, unitsInGroup } from "./control-group.ts";
import { runMeasured, type MeasuredOptions } from "./machine-usage.ts";
import { readRunFacts, recordRunFact } from "./run-facts.ts";
import { CommandRunner, runCommand, type CommandResult } from "./run.ts";

const UNKNOWN: MachineUsage = { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null };
const savedEnv = { ...process.env };
/** Without the folder of the fake `systemd-run` that `test-preload.ts` puts first. */
const REAL_PATH = (savedEnv.PATH ?? "").replace(`${join(savedEnv.FACTORY_TEST_RUN ?? "", "bin")}:`, "");
const hasUserManager = Bun.which("systemd-run", { PATH: REAL_PATH }) !== null && (await isUserManagerReachable());

let home: string;

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "factory-measured-"));
  process.env.PI_CODING_AGENT_DIR = home;
  delete process.env.PI_SESSION_ID;
});

afterEach(() => {
  for (const name of ["PATH", "PI_CODING_AGENT_DIR", "PI_SESSION_ID", "XDG_RUNTIME_DIR"]) {
    if (savedEnv[name] === undefined) delete process.env[name];
    else process.env[name] = savedEnv[name];
  }
  rmSync(home, { recursive: true, force: true });
});

const shell = (script: string) => ["sh", "-c", script];
const measuredProbe = (argv: string[], options: Partial<MeasuredOptions> = {}) => runMeasured(argv, { cwd: home, use: "probe", ...options });

/** The part of a result two runs of one command share. */
function comparable({ exitCode, killed, timedOut, stdout, stdoutTruncated, output }: CommandResult) {
  return { exitCode, killed, timedOut, stdout, stdoutTruncated, output };
}

async function onlyCommandFact(): Promise<CommandFact> {
  const { commands } = await readRunFacts("all");
  expect(commands).toHaveLength(1);
  return commands[0]!;
}

const RESULT_CASES: [string, string[], Partial<MeasuredOptions>][] = [
  ["an exit code and output", shell("echo out; sleep 0.1; echo err >&2; exit 3"), { maxStdoutChars: 100 }],
  ["variables and arguments", ["sh", "-c", 'echo "$GREETING" "$1" \'$HOME\'', "sh", "a  b"], { env: { GREETING: "hi" } }],
  ["the caller's runtime directory, or none", shell("echo ${XDG_RUNTIME_DIR-unset}"), {}],
  ["a command its own signal ends", shell("kill -9 $$"), {}],
  ["a timeout", shell("echo begun; exec sleep 30"), { timeoutMs: 300 }],
  ["a command that does not exist", ["no-such-command-here"], {}],
];

describe("without a reachable user manager", () => {
  beforeEach(() => {
    process.env.XDG_RUNTIME_DIR = home;
  });

  test.each(RESULT_CASES)("%s: the result of runCommand, one fact with unknown figures", async (_name, argv, options) => {
    const plain = await runCommand(argv, { cwd: home, ...options });
    const { usage, ...result } = await measuredProbe(argv, options);
    expect(comparable(result)).toEqual(comparable(plain));
    expect(usage).toEqual(UNKNOWN);
    expect(await onlyCommandFact()).toMatchObject({ exit: plain.exitCode, usage: UNKNOWN, limited: false });
  });

  test("the fact carries the given use, command, booking and subject", async () => {
    const booking = { cores: 2, askedAt: "2026-01-01T00:00:00.000Z", gotAt: "2026-01-01T00:00:05.000Z" };
    const subject = { wave: "wave-a", plan: "plan-a", task: "task-a", agent: "coder:task-a" };
    await measuredProbe(["true"], { use: "suite", command: "the suite", cores: 2, booking, subject });
    expect(await onlyCommandFact()).toMatchObject({ use: "suite", command: "the suite", booking, ...subject, limited: false });
  });

  test("a runner's cancel kills the command, still with one fact", async () => {
    const runner = new CommandRunner();
    const running = measuredProbe(shell("touch begun; exec sleep 30"), { exec: runner.run });
    while (!existsSync(join(home, "begun"))) await Bun.sleep(10);
    runner.cancel();
    expect(await running).toMatchObject({ exitCode: null, killed: true });
    expect((await onlyCommandFact()).exit).toBeNull();
  });

  test("without a subject it is the agent whose session calls", async () => {
    const subject = { agent: "coder:task-a", wave: "wave-a", plan: "plan-a" };
    const launch = { at: "2026-01-01T00:00:00.000Z", role: "coder", session: "session-a", model: null, provider: null, tier: null, thinking: null, release: null } as const;
    await recordRunFact({ fact: "launch", ...launch, ...subject, parts: [] });
    process.env.PI_SESSION_ID = "session-a";
    await measuredProbe(["true"]);
    expect(await onlyCommandFact()).toMatchObject({ ...subject, task: "task-a" });
  });

  test("a fact that cannot be written leaves the result as it is", async () => {
    mkdirSync(join(home, "factory"));
    writeFileSync(join(home, "factory", "run-facts"), "no directory");
    expect(await measuredProbe(shell("echo out; exit 4"))).toMatchObject({ exitCode: 4, output: "out\n", usage: UNKNOWN });
  });
});

describe.skipIf(!hasUserManager)("with a user manager", () => {
  beforeEach(() => {
    process.env.PATH = REAL_PATH;
  });

  const heavyGroup = sliceControlGroup(HEAVY_SLICE);
  /** The script's own group, as the control group directory's last part. */
  const WRITE_GROUP = "cat /proc/self/cgroup > group";
  /** Above bun's default of 5 s: the case waits out the grace that leftover processes get. */
  const LEFTOVER_TEST_TIMEOUT_MS = 30_000;
  const unitOf = (file: string) => readFileSync(join(home, file), "utf8").trim().split("/").at(-1)!;

  /** Whether `pid` runs; a zombie waits for its parent and does nothing. */
  function isRunning(pid: number): boolean {
    try {
      return !/^State:\s+Z/m.test(readFileSync(`/proc/${pid}/status`, "utf8"));
    } catch {
      return false;
    }
  }

  test.each(RESULT_CASES)("%s: the result of runCommand", async (_name, argv, options) => {
    const plain = await runCommand(argv, { cwd: home, ...options });
    expect(comparable(await measuredProbe(argv, options))).toEqual(comparable(plain));
    expect((await onlyCommandFact()).exit).toBe(plain.exitCode);
  });

  test("a short command has known figures, in a unit of its own in the heavy slice", async () => {
    const { usage } = await measuredProbe(shell(`${WRITE_GROUP}; i=0; while [ $i -lt 100000 ]; do i=$((i+1)); done`));
    const fact = await onlyCommandFact();
    expect(fact).toMatchObject({ usage, limited: true });
    expect(usage.cpuUserMs! + usage.cpuSystemMs!).toBeGreaterThan(0);
    expect(usage.memoryPeakBytes).toBeGreaterThan(0);
    expect(usage.pidsPeak).toBeGreaterThan(0);
    const commandGroup = readFileSync(join(home, "group"), "utf8").trim().slice("0::".length);
    expect(join("/sys/fs/cgroup", commandGroup)).toBe(join(heavyGroup, unitOf("group")));
    expect(ownControlGroup()).not.toBe(join(heavyGroup, unitOf("group")));
  });

  test("two busy processes with one core get no more than one core's time", async () => {
    const busyLoop = "timeout 0.6 sh -c 'while :; do :; done'";
    const { usage, durationMs } = await measuredProbe(shell(`${busyLoop} & ${busyLoop}; wait`), { cores: 1 });
    expect((await onlyCommandFact()).limited).toBe(true);
    // The kernel grants the quota per period of 100 ms: one period more than ran is within the limit.
    expect(usage.cpuUserMs! + usage.cpuSystemMs!).toBeLessThanOrEqual(durationMs + 100);
  });

  test.each([
    ["a timeout", "exec sleep 30", { timeoutMs: 500 }],
    ["a normal end", "exit 0", {}],
  ] as const)("after %s neither a process that left the process group nor the unit remains", async (_name, end, options) => {
    await measuredProbe(shell(`${WRITE_GROUP}; setsid sh -c 'trap "" TERM; echo $$ > left; while :; do sleep 1; done' >/dev/null 2>&1 & while [ ! -s left ]; do sleep 0.01; done; ${end}`), options);
    expect(isRunning(Number(readFileSync(join(home, "left"), "utf8")))).toBe(false);
    expect(unitsInGroup(heavyGroup) ?? []).not.toContain(unitOf("group"));
  }, LEFTOVER_TEST_TIMEOUT_MS);

  test("a watcher in a session of its own that outlives the command finishes its clean-up", async () => {
    const watcher = 'while kill -0 "$1" 2>/dev/null; do sleep 1; done; rm folder/file; rmdir folder';
    const startedAt = Date.now();
    await measuredProbe(shell(`mkdir folder; touch folder/file; setsid sh -c '${watcher}' sh $$ >/dev/null 2>&1 & sleep 0.2`));
    const returnedAt = Date.now();
    expect(existsSync(join(home, "folder"))).toBe(false);
    const { startedAt: commandStart, endedAt } = await onlyCommandFact();
    // The watcher's time is not the command's.
    expect(Date.parse(endedAt) - Date.parse(commandStart)).toBeLessThan(returnedAt - startedAt - 500);
  });

  test("a scope that cannot be started: the command runs once, plainly", async () => {
    const binaries = join(home, "bin");
    mkdirSync(binaries);
    writeFileSync(join(binaries, "systemd-run"), "#!/bin/sh\nexit 1\n", { mode: 0o755 });
    process.env.PATH = `${binaries}:${REAL_PATH}`;
    expect(await measuredProbe(shell("echo ran >> runs; exit 5"))).toMatchObject({ exitCode: 5, usage: UNKNOWN });
    expect(readFileSync(join(home, "runs"), "utf8")).toBe("ran\n");
    expect((await onlyCommandFact()).limited).toBe(false);
  });
});
