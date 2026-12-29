/**
 * The machine's core budget: who may start as a table over the pure decision, the bookings in a factory home of each
 * test's own. The test of the enforced limit is skipped without a systemd user manager.
 */
import { afterEach, beforeEach, describe, expect, setSystemTime, spyOn, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { open } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { CommandFact, CoreBooking } from "../answers.ts";
import { isUserManagerReachable, userRuntimeDirectory } from "../base/control-group.ts";
import { procStart } from "../base/lock.ts";
import { readRunFacts, recordRunFact } from "../base/run-facts.ts";
import { REAL_SYSTEMD_PATH, until } from "../base/base-test-kit.ts";
import { type CoreClaim, claimsToStart, type CoreRequest, isWaitingForCores, type MachineBudget, overtakingLimitMs, runBooked, runBookedAttached } from "./core-budget.ts";

const hasUserManager = Bun.which("systemd-run", { PATH: REAL_SYSTEMD_PATH }) !== null && (await isUserManagerReachable(userRuntimeDirectory({})));

describe("who may start", () => {
  /** 16 bookable cores. */
  const BUDGET: MachineBudget = { cores: 20, reserved: 4, suiteCores: 8, suites: 2 };
  const NOW = Date.parse("2026-01-01T12:00:00.000Z");
  /** Past the limit of every use. */
  const LONG = overtakingLimitMs("probe") / 1000 + 60;

  type NamedClaim = CoreClaim & { name: string };
  const claim = (name: string, use: CoreRequest["use"], by: CoreRequest["by"], cores: number, waitedSeconds = 0): NamedClaim => ({
    ...{ name, use, by, cores },
    askedAt: new Date(NOW - waitedSeconds * 1000).toISOString(),
  });
  const held = (use: CoreRequest["use"], cores: number) => claim("held", use, "agent", cores);

  const CASES: { name: string; budget?: Partial<MachineBudget>; held?: NamedClaim[]; waiting: NamedClaim[]; starting: string[] }[] = [
    {
      name: "no more than the bookable cores",
      held: [held("suite", 8)],
      waiting: [claim("a", "probe", "agent", 4, 3), claim("b", "probe", "agent", 4, 2), claim("c", "probe", "agent", 4, 1)],
      starting: ["a 4", "b 4"],
    },
    {
      name: "nothing while more is held than a lowered budget allows",
      budget: { cores: 8 },
      held: [held("suite", 8)],
      waiting: [claim("a", "check", "agent", 1)],
      starting: [],
    },
    {
      name: "no third suite, though its cores are free",
      budget: { cores: 40 },
      held: [held("suite", 8)],
      waiting: [claim("a", "suite", "merge", 8, 2), claim("b", "suite", "merge", 8, 1)],
      starting: ["a 8"],
    },
    {
      name: "checks, then merges, then agents, the oldest first in each",
      waiting: [
        ...[claim("agent", "probe", "agent", 1, 9), claim("young merge", "probe", "merge", 1, 1), claim("old merge", "suite", "merge", 1, 8)],
        ...[claim("young check", "check", "merge", 1, 1), claim("old check", "check", "agent", 1, 2)],
      ],
      starting: ["old check 1", "young check 1", "old merge 1", "young merge 1", "agent 1"],
    },
    {
      name: "a later one on the cores the one ahead cannot use",
      held: [held("suite", 8), held("probe", 4)],
      waiting: [claim("big", "suite", "merge", 8, 5), claim("small", "probe", "agent", 4)],
      starting: ["small 4"],
    },
    {
      name: "not a later one on cores the one ahead takes",
      held: [held("suite", 8)],
      waiting: [claim("big", "suite", "merge", 8, 5), claim("small", "probe", "agent", 4, 9)],
      starting: ["big 8"],
    },
    {
      name: "a younger probe past a suite that waited half a minute",
      budget: { suiteCores: 16 },
      held: [held("probe", 2)],
      waiting: [claim("suite", "suite", "merge", 16, 30), claim("probe", "probe", "agent", 3)],
      starting: ["probe 3"],
    },
    {
      name: "no younger probe past a suite that waited over a minute",
      budget: { suiteCores: 16 },
      held: [held("probe", 2)],
      waiting: [claim("suite", "suite", "merge", 16, 61), claim("probe", "probe", "agent", 3)],
      starting: [],
    },
    {
      name: "a younger probe and check past a probe and a check that waited over a minute",
      held: [held("probe", 12)],
      waiting: [
        ...[claim("check", "check", "agent", 8, 61), claim("probe", "probe", "agent", 8, 61)],
        ...[claim("young check", "check", "agent", 2), claim("young probe", "probe", "agent", 2)],
      ],
      starting: ["young check 2", "young probe 2"],
    },
    {
      name: "no younger probe past a probe past the limit",
      held: [held("probe", 4), held("probe", 4), held("probe", 4)],
      waiting: [claim("old", "probe", "agent", 8, LONG), claim("young", "probe", "agent", 2)],
      starting: [],
    },
    {
      name: "no younger check past a check past the limit",
      held: [held("probe", 4), held("probe", 4), held("probe", 4)],
      waiting: [claim("old", "check", "agent", 8, LONG), claim("young", "check", "agent", 2)],
      starting: [],
    },
    {
      name: "no younger check while a suite past the limit waits for cores",
      held: [held("probe", 5), held("probe", 5)],
      waiting: [claim("suite", "suite", "agent", 8, LONG), claim("check", "check", "agent", 2)],
      starting: [],
    },
    {
      name: "younger checks on the cores a suite past the limit cannot use once a suite it does not fit beside ends",
      held: [held("suite", 8)],
      waiting: [
        claim("suite", "suite", "agent", 12, LONG),
        ...[claim("check", "check", "agent", 2), claim("next check", "check", "agent", 2), claim("third check", "check", "agent", 2)],
      ],
      starting: ["check 2", "next check 2"],
    },
    {
      name: "a suite past the limit before the checks that keep arriving",
      held: [held("probe", 8)],
      waiting: [claim("suite", "suite", "agent", 8, LONG), claim("check", "check", "agent", 2)],
      starting: ["suite 8"],
    },
    {
      name: "a younger suite does not take the place of one past the limit",
      budget: { cores: 40 },
      held: [held("suite", 8)],
      waiting: [claim("old", "suite", "agent", 8, LONG), claim("young", "suite", "merge", 8)],
      starting: ["old 8"],
    },
    {
      name: "a younger check beside a suite past the limit that waits for a suite to end",
      held: [held("suite", 6), held("suite", 6)],
      waiting: [claim("suite", "suite", "agent", 8, LONG), claim("check", "check", "agent", 2), claim("next check", "check", "agent", 2)],
      starting: ["check 2"],
    },
    {
      name: "an older one, though it delays one past the limit",
      held: [held("probe", 10)],
      waiting: [claim("suite", "suite", "merge", 8, LONG), claim("probe", "probe", "agent", 4, LONG + 1)],
      starting: ["probe 4"],
    },
    {
      name: "no measurement beside a command",
      held: [held("check", 1)],
      waiting: [claim("measurement", "measurement", "agent", 8, 5), claim("probe", "probe", "agent", 4)],
      starting: ["probe 4"],
    },
    {
      name: "a measurement once nothing is held, and no command beside it",
      waiting: [claim("measurement", "measurement", "merge", 8, 5), claim("probe", "probe", "agent", 4), claim("suite", "suite", "agent", 4)],
      starting: ["measurement 8"],
    },
    {
      name: "no command while a measurement runs",
      held: [held("measurement", 8)],
      waiting: [claim("check", "check", "merge", 2), claim("measurement", "measurement", "agent", 2)],
      starting: [],
    },
    {
      name: "no younger command while a measurement past the limit waits",
      held: [held("check", 1)],
      waiting: [claim("measurement", "measurement", "agent", 8, LONG), claim("check", "check", "merge", 1)],
      starting: [],
    },
    {
      name: "a size above the bookable cores on all of them, with nothing beside it",
      budget: { cores: 8 },
      waiting: [claim("suite", "suite", "merge", 8), claim("probe", "probe", "agent", 1)],
      starting: ["suite 4"],
    },
    {
      name: "a size above the bookable cores only once all are free",
      budget: { cores: 8 },
      held: [held("check", 1)],
      waiting: [claim("suite", "suite", "agent", 8)],
      starting: [],
    },
    { name: "one core when all are reserved", budget: { cores: 4 }, waiting: [claim("suite", "suite", "agent", 8)], starting: ["suite 1"] },
  ];

  test.each(CASES)("$name", ({ budget, held = [], waiting, starting }) => {
    const started = claimsToStart({ ...BUDGET, ...budget }, held, waiting, NOW);
    expect(started.map(({ name, cores }) => `${name} ${cores}`)).toEqual(starting);
  });
});

describe("the bookings of a factory home", () => {
  const savedEnv = { ...process.env };
  const REQUEST = { use: "probe", by: "agent" } as const;
  let agentDir: string;
  let machineFile: string;

  beforeEach(() => {
    agentDir = mkdtempSync(join(tmpdir(), "factory-cores-"));
    process.env.PI_CODING_AGENT_DIR = agentDir;
    for (const name of ["FACTORY_SLOT_HELD", "FACTORY_TEST_JOBS", "PI_SESSION_ID"]) delete process.env[name];
    machineFile = join(agentDir, "machine.yaml");
    process.env.GIGACHAD_MACHINE_FILE = machineFile;
    setMachine("cores: 4\nreserved: 0\n");
  });

  afterEach(() => {
    setSystemTime();
    for (const name of ["PI_CODING_AGENT_DIR", "GIGACHAD_MACHINE_FILE", "FACTORY_SLOT_HELD", "FACTORY_TEST_JOBS", "PI_SESSION_ID"]) {
      if (savedEnv[name] === undefined) delete process.env[name];
      else process.env[name] = savedEnv[name];
    }
    rmSync(agentDir, { recursive: true, force: true });
  });

  const setMachine = (yaml: string) => writeFileSync(machineFile, yaml);
  const bookProbe = (argv: string[], options: Partial<Parameters<typeof runBooked>[2]> = {}) => runBooked(argv, REQUEST, { cwd: agentDir, ...options });

  /** Holds a probe's cores in this process until `release`. */
  async function holdProbe(): Promise<{ release: () => Promise<void> }> {
    const booked = Promise.withResolvers<void>();
    const ended = Promise.withResolvers<void>();
    const run = bookProbe(["true"], {
      onBooked: () => booked.resolve(),
      exec: async () => {
        await ended.promise;
        return { exitCode: 0, killed: false, timedOut: false, durationMs: 0, stdout: "", stdoutTruncated: false, output: "" };
      },
    });
    await booked.promise;
    return {
      release: async () => {
        ended.resolve();
        await run;
      },
    };
  }

  /** A process of its own that runs `script`, with the module's exports in scope. */
  const startScript = (script: string, env: Record<string, string> = {}, stderr: "inherit" | "pipe" = "inherit") =>
    Bun.spawn(["bun", "-e", `import * as budget from ${JSON.stringify(join(import.meta.dir, "core-budget.ts"))};\n${script}`], {
      ...{ cwd: agentDir, stdout: "pipe", stderr },
      env: { ...process.env, ...env },
    });

  const budgetDir = () => join(agentDir, "factory", "core-budget");
  const bookingIds = () => readdirSync(join(budgetDir(), "bookings")).map((name) => name.replace(".json", ""));
  /** The bookings as their files show them now; `gotAt` is null while one waits. */
  const bookings = () =>
    bookingIds().map((id) => JSON.parse(readFileSync(join(budgetDir(), "bookings", `${id}.json`), "utf8")) as CoreRequest & { cores: number; pid: number; parentPid: number; gotAt: string | null });
  const heldBookings = () => bookings().filter(({ gotAt }) => gotAt !== null);
  const waitingBookings = () => bookings().filter(({ gotAt }) => gotAt === null);
  const heldCores = () => heldBookings().map(({ cores }) => cores);

  /** Another live process, whose bookings the test writes: it never looks at the budget itself. */
  async function startOtherProcess() {
    const child = Bun.spawn(["tail", `--pid=${process.pid}`, "-f", "/dev/null"], { stdout: "ignore" });
    const processStart = await procStart(child.pid);
    return {
      wait: (id: string, cores: number, askedAt: string, mark: { takesGrants?: true }) => {
        const booking = { ...REQUEST, id, cores, askedAt, gotAt: null, pid: child.pid, processStart, parentPid: process.pid, ...mark };
        mkdirSync(join(budgetDir(), "bookings"), { recursive: true });
        writeFileSync(join(budgetDir(), "bookings", `${id}.json`), JSON.stringify(booking));
      },
      end: async () => {
        child.kill();
        await child.exited;
      },
    };
  }

  /** A process that has read the waiting booking `id` under the budget lock; `grant` has it write the grant, the lock stays held. */
  async function startGranter(id: string) {
    const path = JSON.stringify(join(budgetDir(), "bookings", `${id}.json`));
    const script = `
      import { withLock } from ${JSON.stringify(join(import.meta.dir, "..", "base", "lock.ts"))};
      const orders = console[Symbol.asyncIterator]();
      await withLock(${JSON.stringify(join(budgetDir(), "budget.lock"))}, "busy", 0, async () => {
        const booking = await Bun.file(${path}).json();
        console.log("read");
        await orders.next();
        await Bun.write(${path}, JSON.stringify({ ...booking, gotAt: new Date().toISOString() }));
        console.log("granted");
        await orders.next();
      });
      process.exit();`;
    const granter = Bun.spawn(["bun", "-e", script], { cwd: agentDir, stdin: "pipe", stdout: "pipe", stderr: "inherit" });
    const answers = granter.stdout.getReader();
    await answers.read();
    return {
      grant: async () => {
        granter.stdin.write("grant\n");
        await granter.stdin.flush();
        await answers.read();
      },
      end: async () => {
        await granter.stdin.end();
        await granter.exited;
      },
      crash: async () => {
        granter.kill("SIGKILL");
        await granter.exited;
      },
    };
  }

  /**
   * A process whose own `runBooked` may start every waiter and stands still under the budget lock, after it has read the
   * bookings and before it writes a grant; `resume` lets it grant and ends it.
   * It stands still at its machine file, a named pipe that it reads for its size, at its look and again under the lock.
   */
  async function startPausedGranter() {
    const pipe = join(agentDir, "granter-machine.yaml");
    const largeMachine = "cores: 64\nreserved: 0\n";
    const answerNextRead = async () => {
      const reader = await open(pipe, "w");
      await reader.writeFile(largeMachine);
      await reader.close();
    };
    execFileSync("mkfifo", [pipe]);
    const bookingsBefore = bookingIds().length;
    const granter = startScript(`await budget.runBooked(["true"], ${JSON.stringify(REQUEST)}, { cwd: "." });`, { GIGACHAD_MACHINE_FILE: pipe });
    await answerNextRead();
    await until(() => bookingIds().length > bookingsBefore);
    await answerNextRead();
    await until(() => existsSync(join(budgetDir(), "budget.lock")));
    // Opens only once the granter reads the pipe under the lock.
    const pausedRead = await open(pipe, "w");
    return {
      resume: async () => {
        writeFileSync(`${pipe}.regular`, largeMachine);
        renameSync(`${pipe}.regular`, pipe);
        await pausedRead.writeFile(largeMachine);
        await pausedRead.close();
        expect(await granter.exited).toBe(0);
      },
    };
  }

  /** Lets the clock run past every wait for the budget lock until `wait` has ended, either way. */
  async function outlastLockWait(wait: Promise<unknown>): Promise<void> {
    let hasEnded = false;
    const markEnded = () => (hasEnded = true);
    wait.then(markEnded, markEnded);
    while (!hasEnded) {
      setSystemTime(Date.now() + 2 * 60_000);
      await Bun.sleep(20);
    }
  }

  const waitedMs = ({ askedAt, gotAt }: CoreBooking) => Date.parse(gotAt) - Date.parse(askedAt);

  test("a waiter of an older release that is first in line and does not start itself holds up nobody", async () => {
    const olderRelease = await startOtherProcess();
    olderRelease.wait("older", 2, "2026-01-01T00:00:00.000Z", {});
    const deadline = Date.now() + 3000;
    let booking: CoreBooking | null = null;
    await bookProbe(["true"], { stop: () => Date.now() > deadline, onBooked: (got) => (booking = got) });
    expect(booking).not.toBeNull();
    expect(waitedMs(booking!)).toBeLessThan(1000);
    expect(bookingIds()).toEqual(["older"]);
    expect(heldBookings()).toEqual([]);
    await olderRelease.end();
  });

  test("one look grants every waiter that may start, within the budget", async () => {
    const other = await startOtherProcess();
    other.wait("first", 1, "2026-01-01T00:00:00.000Z", { takesGrants: true });
    other.wait("second", 2, "2026-01-01T00:01:00.000Z", { takesGrants: true });
    other.wait("too big", 2, "2026-01-01T00:02:00.000Z", { takesGrants: true });
    let isStopped = false;
    const own = bookProbe(["true"], { stop: () => isStopped });
    await until(() => heldCores().length > 1);
    isStopped = true;
    expect((await own).killed).toBe(true);
    expect(heldCores().sort()).toEqual([1, 2]);
    expect(waitingBookings()).toHaveLength(1);
    await other.end();
  });

  test("a granter killed under the lock is replaced, and what it granted counts as held", async () => {
    setMachine("cores: 4\nreserved: 0\nsuiteCores: 2\n");
    const other = await startOtherProcess();
    other.wait("granted", 2, "2026-01-01T00:00:00.000Z", { takesGrants: true });
    const granter = await startGranter("granted");
    await granter.grant();
    let bookedAtMs = 0;
    let coresWhileRunning: number[] = [];
    const next = bookProbe(["true"], {
      onBooked: ({ gotAt }) => (bookedAtMs = Date.parse(gotAt)),
      exec: async () => {
        coresWhileRunning = heldCores();
        return { exitCode: 0, killed: false, timedOut: false, durationMs: 0, stdout: "", stdoutTruncated: false, output: "" };
      },
    });
    await until(() => isWaitingForCores([process.pid]));
    other.wait("younger", 2, new Date().toISOString(), { takesGrants: true });
    const killedAtMs = Date.now();
    await granter.crash();
    await next;
    expect(bookedAtMs - killedAtMs).toBeLessThan(1000);
    expect(coresWhileRunning).toEqual([2, 2]);
    await other.end();
  });

  test("a wait stopped while another process holds the budget lock leaves no booking behind", async () => {
    const holder = await holdProbe();
    const [holderId] = bookingIds();
    let isStopped = false;
    let hasSeenStop = false;
    const waiter = bookProbe(["true"], { stop: () => (hasSeenStop = isStopped) });
    await until(() => isWaitingForCores([process.pid]));
    const granter = await startGranter(bookingIds().find((id) => id !== holderId)!);
    isStopped = true;
    await until(() => hasSeenStop);
    // Time for a removal that does not wait for the lock: the grant would then bring the booking back.
    await Promise.race([waiter, Bun.sleep(200)]);
    await granter.grant();
    await granter.end();
    expect((await waiter).killed).toBe(true);
    expect(bookingIds()).toEqual([holderId!]);
    await holder.release();
  });

  test("a wait stopped while the budget lock stays busy ends as killed, and a late granter does not bring its booking back", async () => {
    const holder = await holdProbe();
    const [holderId] = bookingIds();
    let isStopped = false;
    const waiter = bookProbe(["true"], { stop: () => isStopped });
    await until(() => isWaitingForCores([process.pid]));
    const granter = await startPausedGranter();
    isStopped = true;
    await outlastLockWait(waiter);
    expect((await waiter).killed).toBe(true);
    await granter.resume();
    expect(bookingIds()).toEqual([holderId!]);
    await holder.release();
  });

  test("a wait that fails while the budget lock stays busy keeps its own error and leaves no booking behind", async () => {
    const holder = await holdProbe();
    const [holderId] = bookingIds();
    const waiter = bookProbe(["true"]);
    await until(() => isWaitingForCores([process.pid]));
    const granter = await startGranter(bookingIds().find((id) => id !== holderId)!);
    setMachine("suites: 1.5\n");
    await outlastLockWait(waiter);
    await expect(waiter).rejects.toMatchObject({ name: "MachineFileError" });
    expect(bookingIds()).toEqual([holderId!]);
    await granter.crash();
    await holder.release();
  });

  test("a granted waiter runs while the budget lock is busy, though another waiter may start", async () => {
    const holder = await holdProbe();
    const [holderId] = bookingIds();
    const waiter = bookProbe(["true"]);
    await until(() => isWaitingForCores([process.pid]));
    const granter = await startGranter(bookingIds().find((id) => id !== holderId)!);
    const other = await startOtherProcess();
    other.wait("may start", 1, new Date().toISOString(), { takesGrants: true });
    await granter.grant();
    setMachine("cores: 64\nreserved: 0\n");
    const ended = await Promise.race([waiter, Bun.sleep(4000)]);
    await granter.end();
    expect(ended).toMatchObject({ exitCode: 0 });
    await other.end();
    await holder.release();
  });

  test("the booked command gets its cores and the held mark, onBooked and the fact its booking", async () => {
    const bookings: CoreBooking[] = [];
    const result = await bookProbe(["sh", "-c", "echo $FACTORY_TEST_JOBS $FACTORY_SLOT_HELD $OWN"], { env: { OWN: "own" }, onBooked: (booking) => bookings.push(booking) });
    expect(result.output.trim()).toBe("4 1 own");
    expect(bookings).toEqual([{ cores: 4, askedAt: expect.any(String), gotAt: expect.any(String) }]);
    const { commands } = await readRunFacts("all");
    expect(commands.map(({ use, booking }) => ({ use, booking }))).toEqual([{ use: "probe", booking: bookings[0] }]);
    expect(heldBookings()).toEqual([]);
  });

  test("a waiter shows by its pid and its parent's, and runs once the cores are free", async () => {
    const holder = await holdProbe();
    const waiter = bookProbe(["sh", "-c", "exit 3"]);
    await until(() => isWaitingForCores([process.pid]));
    expect(heldBookings()).toMatchObject([{ ...REQUEST, cores: 4, pid: process.pid }]);
    expect(waitingBookings()).toMatchObject([{ ...REQUEST, pid: process.pid, parentPid: process.ppid }]);
    expect(await Promise.all([[process.pid], [process.ppid], [1], []].map(isWaitingForCores))).toEqual([true, true, false, false]);
    await holder.release();
    expect((await waiter).exitCode).toBe(3);
    expect(await isWaitingForCores([process.pid])).toBe(false);
  });

  test("stop ends the wait as a killed command that never ran", async () => {
    const holder = await holdProbe();
    let isStopped = false;
    let hasRun = false;
    const waiter = bookProbe(["true"], { stop: () => isStopped, onBooked: () => (hasRun = true) });
    await until(() => isWaitingForCores([process.pid]));
    isStopped = true;
    expect(await waiter).toMatchObject({ exitCode: null, killed: true });
    expect(hasRun).toBe(false);
    expect(waitingBookings()).toEqual([]);
    await holder.release();
  });

  test("a dead holder's cores are free at the next booking", async () => {
    // The command ends with the process that booked it, so the test leaves none behind.
    const holder = startScript(`await budget.runBooked(["tail", "--pid=" + process.pid, "-f", "/dev/null"], ${JSON.stringify(REQUEST)}, { cwd: ".", onBooked: () => console.log("booked") });`);
    await holder.stdout.getReader().read();
    expect(heldBookings().map(({ pid }) => pid)).toEqual([holder.pid]);
    holder.kill("SIGKILL");
    await holder.exited;
    expect((await bookProbe(["true"])).exitCode).toBe(0);
  });

  test.each<[string, Record<string, string>, Record<string, string> | undefined]>([
    ["the given env", {}, { FACTORY_SLOT_HELD: "1" }],
    ["the process env", { FACTORY_SLOT_HELD: "1" }, undefined],
    ["the process env under additions that do not name it", { FACTORY_SLOT_HELD: "1" }, { OWN: "own" }],
  ])("with FACTORY_SLOT_HELD in %s it runs at once and books nothing", async (_name, processEnv, env) => {
    const holder = await holdProbe();
    Object.assign(process.env, processEnv);
    let hasBooked = false;
    const result = await bookProbe(["sh", "-c", "exit 5"], { env, onBooked: () => (hasBooked = true) });
    expect(result).toMatchObject({ exitCode: 5, usage: { cpuUserMs: null } });
    expect(hasBooked).toBe(false);
    expect((await readRunFacts("all")).commands).toEqual([]);
    await holder.release();
  });

  test("an empty FACTORY_SLOT_HELD in the additions books inside a booked command", async () => {
    process.env.FACTORY_SLOT_HELD = "1";
    let booking: CoreBooking | null = null;
    await bookProbe(["true"], { env: { FACTORY_SLOT_HELD: "" }, onBooked: (got) => (booking = got) });
    expect(booking).toMatchObject({ cores: 4 });
    expect((await readRunFacts("all")).commands).toMatchObject([{ booking }]);
  });

  describe("named tests of an attached command", () => {
    const SESSION = "stuck session";

    /** A slow failure of test `a` by task `t1`, `minutesAgo`. */
    const recordSlowFailure = (minutesAgo: number) =>
      recordRunFact({
        ...{ fact: "command", wave: null, plan: null, task: "t1", agent: "coder:t1", use: "probe", command: "run a", booking: null },
        startedAt: new Date(Date.now() - minutesAgo * 60_000 - 61_000).toISOString(),
        endedAt: new Date(Date.now() - minutesAgo * 60_000).toISOString(),
        ...{ exit: 1, limited: true, usage: { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null } },
        tests: [{ name: "a", outcome: "failed" }],
      });

    beforeEach(async () => {
      process.env.PI_SESSION_ID = SESSION;
      await recordRunFact({
        ...{ fact: "launch", at: new Date().toISOString(), agent: "coder:t1", role: "coder", wave: null, plan: null, session: SESSION },
        ...{ model: null, provider: null, tier: null, thinking: null, release: null, parts: [] },
      });
    });

    /** Runs `script` as a command that takes 61 s by the clock, and answers its exit code and the hints. */
    async function runSlowly(script: string): Promise<{ exitCode: number; hints: string[] }> {
      const hints = spyOn(console, "error").mockImplementation(() => {});
      try {
        const run = runBookedAttached(["sh", "-c", `${script}\n: > begun; until [ -e go ]; do sleep 0.01; done; exit 1`], REQUEST, agentDir);
        await until(() => existsSync(join(agentDir, "begun")));
        setSystemTime(Date.now() + 61_000);
        writeFileSync(join(agentDir, "go"), "");
        const exitCode = await run;
        return { exitCode, hints: hints.mock.calls.map(String).filter((hint) => hint.includes("intercom")) };
      } finally {
        hints.mockRestore();
      }
    }

    const report = (lines: string) => `printf '${lines}' > "$FACTORY_TEST_REPORT"`;

    test.each<[string, number, string, number]>([
      ["the third slow failure in a row prints the hint", 2, report("failed\\ta\\n"), 1],
      ["the second prints none", 1, report("failed\\ta\\n"), 0],
      ["a pass prints none", 2, report("passed\\ta\\n"), 0],
    ])("%s", async (_name, failuresBefore, script, hintCount) => {
      for (let minutesAgo = failuresBefore; minutesAgo > 0; minutesAgo--) await recordSlowFailure(minutesAgo);
      const { exitCode, hints } = await runSlowly(script);
      expect(exitCode).toBe(1);
      expect(hints).toHaveLength(hintCount);
    });

    test.each<[string, string, CommandFact["tests"]]>([
      ["a written report", report("passed\\tb c\\nnoise\\nfailed\\ta::d\\n"), [{ name: "b c", outcome: "passed" }, { name: "a::d", outcome: "failed" }]],
      ["no report", "true", undefined],
      ["a report that cannot be read", 'mkdir "$FACTORY_TEST_REPORT"', undefined],
    ])("%s gives the fact its tests", async (_name, script, tests) => {
      expect((await runSlowly(script)).exitCode).toBe(1);
      const { commands } = await readRunFacts("all");
      expect(commands.map((command) => command.tests)).toEqual([tests]);
    });
  });

  describe("attached", () => {
    const attached = (argv: string[], folder?: string, stderr?: "pipe") =>
      startScript(`process.exit(await budget.runBookedAttached(${JSON.stringify(argv)}, ${JSON.stringify(REQUEST)}, ${JSON.stringify(folder)}));`, {}, stderr);

    /** Without the line on unenforced cores, which depends on the machine. */
    const waitLines = (stderr: string) => stderr.split("\n").filter((line) => line !== "" && !line.includes("not enforced"));

    test("a command that must wait says for which cores and behind which command before it starts, and when it got them", async () => {
      const holder = await holdProbe();
      const run = attached(["sh", "-c", "echo out"], undefined, "pipe");
      const errors = (run.stderr as ReadableStream<Uint8Array>).getReader();
      const decoder = new TextDecoder();
      let stderr = decoder.decode((await errors.read()).value);
      expect(await isWaitingForCores([run.pid])).toBe(true);
      expect(waitLines(stderr)).toEqual([expect.stringMatching(/4 cores.*`true`/)]);
      await holder.release();
      for (let chunk = await errors.read(); !chunk.done; chunk = await errors.read()) stderr += decoder.decode(chunk.value);
      expect(waitLines(stderr)).toEqual([expect.any(String), expect.stringContaining("got 4 cores")]);
      expect(await new Response(run.stdout).text()).toBe("out\n");
    });

    test("a command that starts at once says nothing about cores", async () => {
      const run = attached(["true"], undefined, "pipe");
      expect(waitLines(await new Response(run.stderr as ReadableStream).text())).toEqual([]);
      expect(await run.exited).toBe(0);
    });

    test("the command runs in the folder on the caller's streams, its exit code is the answer", async () => {
      const run = attached(["sh", "-c", "echo $PWD $FACTORY_TEST_JOBS; exit 7"], tmpdir());
      expect(await run.exited).toBe(7);
      expect((await new Response(run.stdout).text()).trim()).toBe(`${tmpdir()} 4`);
    });

    test("a signal reaches the command and answers as 128 + signal", async () => {
      const run = attached(["sh", "-c", "echo begun; exec sleep 30"]);
      await run.stdout.getReader().read();
      run.kill("SIGTERM");
      expect(await run.exited).toBe(128 + 15);
    });

    test("inside a booked command it books nothing, in a folder of its own too", async () => {
      const holder = await holdProbe();
      process.env.FACTORY_SLOT_HELD = "1";
      expect(await attached(["sh", "-c", "exit 3"], tmpdir()).exited).toBe(3);
      await holder.release();
    });
  });

  test.each<[string, string[], CoreRequest["use"]]>([
    ["factory slot -- <command>", [], "probe"],
    ["factory slot --use check -- <command>", ["--use", "check"], "check"],
  ])("%s passes the exit code on and records its use", async (_name, options, use) => {
    const cli = join(import.meta.dir, "..", "cli.ts");
    const run = Bun.spawn(["bun", cli, "slot", ...options, "--", "sh", "-c", "exit 7"], { cwd: agentDir, stdout: "ignore", stderr: "inherit" });
    expect(await run.exited).toBe(7);
    const { commands } = await readRunFacts("all");
    expect(commands.map((command) => ({ use: command.use, exit: command.exit }))).toEqual([{ use, exit: 7 }]);
  });

  test.each(["slot", "borrow"])("factory %s --help prints the usage while all cores are held", async (name) => {
    const holder = await holdProbe();
    const cli = join(import.meta.dir, "..", "cli.ts");
    const run = Bun.spawn(["bun", cli, name, "--help"], { cwd: agentDir, stdout: "pipe", stderr: "inherit" });
    expect(await run.exited).toBe(0);
    expect(await new Response(run.stdout).text()).toStartWith("usage: factory");
    await holder.release();
  });

  describe("factory slot in an environment as bare as that of factory/gates.sh", () => {
    async function slotFromBareEnvironment(script: string, additions: Record<string, string> = {}) {
      const passedOn = ["HOME", "TMPDIR", "PI_CODING_AGENT_DIR", "GIGACHAD_MACHINE_FILE", "TEST_RUN_FOLDER", "FACTORY_MACHINE_SAMPLER"];
      const env = { ...Object.fromEntries(passedOn.map((name) => [name, process.env[name]])), PATH: REAL_SYSTEMD_PATH, ...additions };
      const cli = join(import.meta.dir, "..", "cli.ts");
      const run = Bun.spawn(["bun", cli, "slot", "--", "sh", "-c", script], { cwd: agentDir, env, stdout: "pipe", stderr: "pipe" });
      const [stdout, stderr, exitCode] = await Promise.all([new Response(run.stdout).text(), new Response(run.stderr).text(), run.exited]);
      return { lines: stdout.trim().split("\n"), stderr, exitCode };
    }

    test.skipIf(!hasUserManager).each<[string, Record<string, string>, string]>([
      ["no", {}, "4 unset"],
      ["an empty", { XDG_RUNTIME_DIR: "" }, "4"],
    ])("with %s XDG_RUNTIME_DIR the kernel holds the command to the booked cores, and it sees the variable as it was", async (_name, additions, seen) => {
      const readQuota = "cat /sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)/cpu.max";
      const { lines, stderr } = await slotFromBareEnvironment(`${readQuota}; echo $FACTORY_TEST_JOBS \${XDG_RUNTIME_DIR-unset}`, additions);
      expect(lines).toEqual(["400000 100000", seen]);
      expect(stderr).toBe("");
    });

    test("without a user manager the command runs, and stderr names the cores nothing enforces", async () => {
      const { lines, stderr, exitCode } = await slotFromBareEnvironment("echo $FACTORY_TEST_JOBS; exit 7", { XDG_RUNTIME_DIR: agentDir });
      expect({ lines, exitCode }).toEqual({ lines: ["4"], exitCode: 7 });
      expect(stderr).toMatch(/^[^\n]*\b4 booked cores are not enforced[^\n]*\n$/);
    });
  });

  describe("the machine file", () => {
    test("an invalid one fails a new booking and a waiting one, naming file and entry", async () => {
      const holder = await holdProbe();
      const waiter = bookProbe(["true"]);
      await until(() => isWaitingForCores([process.pid]));
      setMachine("suites: 1.5\n");
      const failure = { name: "MachineFileError", message: expect.stringContaining(`${machineFile}: suites: `) };
      await expect(waiter).rejects.toMatchObject(failure);
      await expect(bookProbe(["true"])).rejects.toMatchObject(failure);
      await holder.release();
    });

    test("a changed file acts on the next booking", async () => {
      const bookedCores = async () => (await bookProbe(["sh", "-c", "echo $FACTORY_TEST_JOBS"])).output.trim();
      expect(await bookedCores()).toBe("4");
      setMachine("cores: 3\nreserved: 0\n");
      expect(await bookedCores()).toBe("3");
    });
  });
});
