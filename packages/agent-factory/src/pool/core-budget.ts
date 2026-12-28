/**
 * The machine's one budget of cores for heavy commands (contract core-budget): a command waits until its cores are free,
 * then runs measured and limited to them.
 * - `claimsToStart` alone decides who may start: pure, over the machine's budget, what is held and who waits.
 *   `wantedCores` alone decides how many cores a request wants, for a check or probe by `core-sizes.ts`
 * - State under `<factory home>/core-budget`: one file per booking in `bookings/`, waiting until it has a `gotAt`,
 *   `budget.lock`, under which every booking gets its cores, and `sizes.json` (`core-sizes.ts`). A booking whose process died counts no more
 * - Every waiter looks once a second, and whoever gets the lock grants cores to all waiters that may start, not only to
 *   itself. A waiter runs once its booking is held, whoever granted it. A granter that dies is replaced by the next look
 * - A waiter of an older release (its booking lacks `takesGrants`) never reads a grant: it is granted nothing, holds up
 *   nobody and starts itself by its own rule, under the same lock
 * - A granter rewrites waiting bookings only. So a held booking is removed without the lock, a waiting one under it:
 *   a granter that has read it would else write it again
 * - A browser neither books nor takes cores from commands: `base/spawn.ts` limits all of them together
 * - Its size comes from the machine file (package `machine-settings`), read at every look: a waiter follows a changed
 *   file and fails on an invalid one
 * - A command inside a booked one (`FACTORY_SLOT_HELD` in the environment it would get) books nothing: waiting for cores
 *   its parent holds could deadlock
 * - Works with `base/machine-usage.ts`, which enforces the cores and records the wait as the command's `booking`. Where
 *   it cannot enforce them the command runs all the same; only one on the caller's own streams says so, on stderr
 * - A command on the caller's own streams that does not get its cores at once says so on stderr, naming the commands
 *   that hold cores or whose turn comes first, and again when it got them
 * - Only a command on the caller's own streams gets a test report file. Where its tests make a report of
 *   `test-streaks.ts` due, a hint on stderr says so
 */
import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { readdir, readFile, rm } from "node:fs/promises";
import { constants, tmpdir } from "node:os";
import { join } from "node:path";
import { machineSettings, type MachineSettings } from "machine-settings";
import type { CommandUse, CoreBooking, MachineUsage } from "../answers.ts";
import { procAlive, procStart, withLock } from "../base/lock.ts";
import { commandName, runMeasured, type MeasuredOptions, type MeasuredResult, type RecordedCommand } from "../base/machine-usage.ts";
import { readCommands } from "../base/run-facts.ts";
import { runCommand, SLOT_HELD_ENV, TEST_JOBS_ENV, type CommandResult, type Exec } from "../base/run.ts";
import { factoryHome } from "../base/home.ts";
import { duration, ifMissing, isBusy, writeAtomic } from "../base/util.ts";
import { recordedSize } from "./core-sizes.ts";
import { stuckTests } from "./test-streaks.ts";

const SUITE_OVERTAKING_LIMIT_MS = 60_000;
const OVERTAKING_LIMIT_MS = 10 * 60_000;
/** How often a waiting process looks again. */
const POLL_MS = 1000;
const LOCK_WAIT_MS = 60_000;
const MINUTE_MS = 60_000;

/** A browser is never booked. */
export type CoreRequest = { use: Exclude<CommandUse, "browser">; by: "merge" | "agent" };

export type MachineBudget = Pick<MachineSettings, "cores" | "reserved" | "suiteCores" | "suites">;

export type CoresLook = {
  cores: number;
  reserved: number;
  held: (CoreRequest & { cores: number; pid: number; since: string })[];
  waiting: (CoreRequest & { pid: number; parentPid: number; since: string })[];
};

export type BookedOptions = Omit<MeasuredOptions, "use" | "cores" | "booking"> & {
  /** Turns true to end the wait: the command is answered as killed and never runs. */
  stop?: () => boolean;
  /** Called once, when the cores are held and before the command starts; never inside a booked command. */
  onBooked?: (booking: CoreBooking) => void;
  /** Called once, when the cores are not held at once, with one line on what the command waits for and behind what. */
  onWait?: (line: string) => void;
};

/** What the decision sees of a booking: the cores it holds, or wants while it waits. */
export type CoreClaim = CoreRequest & { cores: number; askedAt: string };

type Booking = CoreClaim & {
  id: string;
  pid: number;
  /** The start time of `pid`, which a reused pid never repeats. */
  processStart: string;
  parentPid: number;
  /** The name the command is recorded under; absent in bookings of older releases. */
  command?: string;
  /** null: it waits. */
  gotAt: string | null;
  /** Its process runs on cores another one granted it; absent in bookings of older releases. */
  takesGrants?: true;
};
type HeldBooking = Booking & { gotAt: string };

const KILLED: CommandResult = { exitCode: null, killed: true, timedOut: false, durationMs: 0, stdout: "", stdoutTruncated: false, output: "" };
const NOTHING_MEASURED: MachineUsage = { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null };

/** The cores a request to run `command` wants; `claimsToStart` caps them by what the machine can book at all. */
async function wantedCores({ use }: CoreRequest, command: string, { suiteCores }: MachineBudget): Promise<number> {
  switch (use) {
    case "suite":
    case "measurement":
      return suiteCores;
    case "check":
    case "probe":
      return recordedSize(use, command, suiteCores);
  }
}

const bookableCores = ({ cores, reserved }: MachineBudget): number => Math.max(1, cores - reserved);

/**
 * The waiting claims that may start now, each with the cores it gets.
 * - Checks, then merges, then agents, the oldest first within each; one that cannot start lets the next ones pass
 * - Nothing passes a claim that waited longer than its `overtakingLimitMs` where that would delay it, unless it is older
 */
export function claimsToStart<Claim extends CoreClaim>(
  budget: MachineBudget,
  held: readonly CoreClaim[],
  waiting: readonly Claim[],
  nowMs: number,
): Claim[] {
  const commandCores = bookableCores(budget);
  const queue = waiting.map((claim) => ({ ...claim, cores: Math.min(claim.cores, commandCores) })).sort(byTurn);
  const overdue = queue.filter((claim) => nowMs - askedMs(claim) > overtakingLimitMs(claim.use));
  const starting: Claim[] = [];
  for (const claim of queue) {
    const holding = [...held, ...starting];
    const freeCores = commandCores - sumCores(holding);
    const canStart = claim.cores <= freeCores && mustEndBefore(claim, holding, budget).length === 0;
    if (!canStart) continue;
    const olderOverdue = overdue.filter((other) => !starting.includes(other) && askedMs(other) < askedMs(claim));
    const isDelaying = olderOverdue.some((other) => delays(claim, other, holding, freeCores, budget));
    if (!isDelaying) starting.push(claim);
  }
  return starting;
}

/** How long a claim may be overtaken. A suite's is short: it needs many cores free at once, which small commands keep taking. */
export function overtakingLimitMs(use: CoreRequest["use"]): number {
  return use === "suite" ? SUITE_OVERTAKING_LIMIT_MS : OVERTAKING_LIMIT_MS;
}

/** Whether `overdue` could start later than it can now if `claim` started before it. */
function delays(claim: CoreClaim, overdue: CoreClaim, held: readonly CoreClaim[], freeCores: number, budget: MachineBudget): boolean {
  const awaited = mustEndBefore(overdue, held, budget);
  const hasMoreToAwait = mustEndBefore(overdue, [...held, claim], budget).length > awaited.length;
  const freeCoresAtItsTurn = freeCores + sumCores(awaited);
  return hasMoreToAwait || claim.cores + overdue.cores > freeCoresAtItsTurn;
}

/** The held claims that must end before `claim` may start; of further suites over the limit the smallest. */
function mustEndBefore(claim: CoreClaim, held: readonly CoreClaim[], budget: MachineBudget): CoreClaim[] {
  const blocking = held.filter((other) => isExcluding(claim, other) || claim.cores + other.cores > bookableCores(budget));
  if (claim.use !== "suite") return blocking;
  const otherSuites = held.filter((other) => other.use === "suite" && !blocking.includes(other)).sort((a, b) => a.cores - b.cores);
  return [...blocking, ...otherSuites.slice(0, Math.max(0, otherSuites.length - budget.suites + 1))];
}

/** Whether the two never run together: a measurement and any other command. */
function isExcluding(a: CoreClaim, b: CoreClaim): boolean {
  return a.use === "measurement" || b.use === "measurement";
}

function byTurn(a: CoreClaim, b: CoreClaim): number {
  return turnRank(a) - turnRank(b) || askedMs(a) - askedMs(b);
}

function turnRank({ use, by }: CoreRequest): number {
  if (use === "check") return 0;
  return by === "merge" ? 1 : 2;
}

const askedMs = ({ askedAt }: CoreClaim): number => Date.parse(askedAt);

const sumCores = (claims: readonly CoreClaim[]): number => claims.reduce((sum, { cores }) => sum + cores, 0);

const stateDir = (): string => join(factoryHome(), "core-budget");
const bookingsDir = (): string => join(stateDir(), "bookings");
const bookingPath = (id: string): string => join(bookingsDir(), `${id}.json`);
const writeBooking = (booking: Booking): Promise<void> => writeAtomic(bookingPath(booking.id), JSON.stringify(booking));
const removeBooking = (id: string): Promise<void> => rm(bookingPath(id), { force: true });
const withBudgetLock = (act: () => Promise<void>): Promise<void> =>
  withLock(join(stateDir(), "budget.lock"), "the machine's core budget is busy", LOCK_WAIT_MS, act);

/** Removes a booking that may still wait, under the lock; without it when the lock stays busy. */
async function removeWaitingBooking(id: string): Promise<void> {
  try {
    await withBudgetLock(() => removeBooking(id));
  } catch (error) {
    await removeBooking(id);
    if (!isBusy(error)) throw error;
  }
}

/** The bookings of live processes; the files of dead ones are removed. */
async function readBookings(): Promise<Booking[]> {
  const names = await ifMissing(readdir(bookingsDir()), []);
  const bookings: Booking[] = [];
  for (const name of names.filter((file) => file.endsWith(".json"))) {
    const text = await ifMissing(readFile(join(bookingsDir(), name), "utf8"), null);
    if (text === null) continue;
    const booking = JSON.parse(text) as Booking;
    if (await procAlive(booking.pid, booking.processStart)) bookings.push(booking);
    else await removeBooking(booking.id);
  }
  return bookings;
}

const isHeld = (booking: Booking): booking is HeldBooking => booking.gotAt !== null;

async function newBooking(request: CoreRequest, command: string): Promise<Booking> {
  const processStart = await procStart(process.pid);
  if (processStart === null) throw new Error(`cannot read the start time of process ${process.pid}`);
  const cores = await wantedCores(request, command, machineSettings());
  return {
    ...request,
    command,
    id: randomUUID(),
    cores,
    askedAt: new Date().toISOString(),
    gotAt: null,
    pid: process.pid,
    processStart,
    parentPid: process.ppid,
    takesGrants: true,
  };
}

/** The waiting bookings that take grants and may start now, each with the cores it gets. */
async function startableBookings(): Promise<Booking[]> {
  const bookings = await readBookings();
  const waiting = bookings.filter((booking) => !isHeld(booking) && booking.takesGrants);
  return claimsToStart(machineSettings(), bookings.filter(isHeld), waiting, Date.now());
}

/** Gives every waiting booking that may start its cores, whichever process waits for them. */
async function grantCores(): Promise<void> {
  // A look without the lock first, so that the many looks of waiting processes never queue for it.
  if ((await startableBookings()).length === 0) return;
  await withBudgetLock(async () => {
    const gotAt = new Date().toISOString();
    for (const booking of await startableBookings()) {
      // Gone when its owner found the lock busy for too long and removed it without.
      if (existsSync(bookingPath(booking.id))) await writeBooking({ ...booking, gotAt });
    }
  });
}

async function readHeldBooking(id: string): Promise<HeldBooking | null> {
  const booking = JSON.parse(await readFile(bookingPath(id), "utf8")) as Booking;
  return isHeld(booking) ? booking : null;
}

const elapsedSince = (at: string): string => {
  const ms = Date.now() - Date.parse(at);
  return ms < MINUTE_MS ? `${Math.round(ms / 1000)}s` : duration(ms);
};

const bookingName = ({ command }: Booking): string => (command === undefined ? "a command of an older release" : `\`${command}\``);

/** One line on the cores `own` waits for, the commands that hold cores and the waiting ones whose turn comes first. */
async function describeWait(own: Booking): Promise<string> {
  const others = (await readBookings()).filter((booking) => booking.id !== own.id);
  const holding = others.filter(isHeld).map((booking) => `${bookingName(booking)} holds ${booking.cores}, running ${elapsedSince(booking.gotAt)}`);
  const ahead = others
    .filter((booking) => !isHeld(booking) && booking.takesGrants && byTurn(booking, own) < 0)
    .sort(byTurn)
    .map((booking) => `${bookingName(booking)} is ahead, waiting ${elapsedSince(booking.askedAt)}`);
  const cores = Math.min(own.cores, bookableCores(machineSettings()));
  return `factory: waiting for ${cores} cores: ${[...holding, ...ahead].join("; ")}`;
}

/** Waits until the cores of `own` are held; null when `stop()` ended the wait. The caller removes the booking. */
async function waitForCores(own: Booking, stop: () => boolean, onWait?: (line: string) => void): Promise<HeldBooking | null> {
  await writeBooking(own);
  let hasSaidWait = false;
  while (!stop()) {
    // Before granting to others, which can wait for the lock while the cores already held stand idle.
    const heldBefore = await readHeldBooking(own.id);
    if (heldBefore !== null) return heldBefore;
    await grantCores();
    const heldNow = await readHeldBooking(own.id);
    if (heldNow !== null) return heldNow;
    if (onWait !== undefined && !hasSaidWait) {
      onWait(await describeWait(own));
      hasSaidWait = true;
    }
    await Bun.sleep(POLL_MS);
  }
  return null;
}

/** Runs `argv` measured on the cores of `request`, once they are free; at once and unbooked inside a booked command. */
export async function runBooked(argv: string[], request: CoreRequest, options: BookedOptions): Promise<MeasuredResult> {
  const { stop = () => false, onBooked, onWait, ...measuredOptions } = options;
  const isInsideBooked = Boolean({ ...process.env, ...options.env }[SLOT_HELD_ENV]);
  if (isInsideBooked) {
    const { command, subject, exec = runCommand, ...commandOptions } = measuredOptions;
    return { ...(await exec(argv, commandOptions)), usage: NOTHING_MEASURED, limited: false };
  }
  // Named here for the fact too: a size is looked up by the name the runs are recorded under.
  const command = options.command ?? commandName(argv);
  const own = await newBooking(request, command);
  let held: HeldBooking | null = null;
  try {
    held = await waitForCores(own, stop, onWait);
    if (held === null) return { ...KILLED, usage: NOTHING_MEASURED, limited: false };
    const { cores, askedAt, gotAt } = held;
    const booking: CoreBooking = { cores, askedAt, gotAt };
    onBooked?.(booking);
    const env = { ...options.env, [TEST_JOBS_ENV]: String(cores), [SLOT_HELD_ENV]: "1" };
    return await runMeasured(argv, { ...measuredOptions, command, env, use: request.use, cores, booking });
  } finally {
    await (held === null ? removeWaitingBooking(own.id) : removeBooking(own.id));
  }
}

/**
 * `runBooked` for a command line, on this process's own streams and in `folder` (absent: the caller's): the command's exit code, 128 + the signal that ended it.
 * When the booked cores were not enforced, a line on stderr says so once the command ended: only then it is known.
 */
export async function runBookedAttached(argv: string[], request: CoreRequest, folder?: string): Promise<number> {
  let signal = null as NodeJS.Signals | null;
  let child: ReturnType<typeof Bun.spawn> | null = null;
  let bookedCores: number | null = null;
  let hasWaited = false;
  let recorded = null as RecordedCommand | null;
  const runAttached: Exec = async (command, { cwd, env, spawnAs }) => {
    if (signal !== null) return KILLED;
    const startedMs = Date.now();
    const running = Bun.spawn(spawnAs?.(command) ?? command, { cwd, stdio: ["inherit", "inherit", "inherit"], env: { ...process.env, ...env } });
    child = running;
    await running.exited;
    if (running.signalCode !== null) signal = running.signalCode as NodeJS.Signals;
    return { ...KILLED, exitCode: running.exitCode, killed: signal !== null, durationMs: Date.now() - startedMs };
  };
  const forward = (received: NodeJS.Signals) => {
    signal ??= received;
    child?.kill(received);
  };
  const signals: NodeJS.Signals[] = ["SIGINT", "SIGTERM", "SIGHUP"];
  for (const name of signals) process.on(name, forward);
  try {
    const env = folder === undefined ? undefined : { PWD: folder };
    const { exitCode, limited } = await runBooked(argv, request, {
      cwd: folder ?? process.cwd(),
      env,
      exec: runAttached,
      stop: () => signal !== null,
      onWait: (line) => {
        hasWaited = true;
        console.error(line);
      },
      onBooked: ({ cores, askedAt }) => {
        bookedCores = cores;
        if (hasWaited) console.error(`factory: got ${cores} cores after ${elapsedSince(askedAt)}`);
      },
      testReport: join(tmpdir(), `factory-test-report-${randomUUID()}`),
      onRecorded: (fact) => (recorded = fact),
    });
    const hasRunUnlimited = bookedCores !== null && child !== null && !limited;
    if (hasRunUnlimited) console.error(`factory: the ${bookedCores} booked cores are not enforced, the command could use more: no systemd scope with a CPU quota`);
    if (recorded !== null) await hintAtStuckTests(recorded);
    return exitCode ?? 128 + constants.signals[signal ?? "SIGTERM"];
  } finally {
    for (const name of signals) process.off(name, forward);
  }
}

/** One line on stderr when the run of `fact` made a report of a stuck test due. */
async function hintAtStuckTests({ task, wave, endedAt, tests }: RecordedCommand): Promise<void> {
  if (task === null || tests === undefined) return;
  try {
    const stuck = stuckTests(await readCommands(wave)).filter((streak) => streak.task === task && streak.at === endedAt);
    if (stuck.length === 0) return;
    const failures = stuck.map(({ test, runs, spentMs }) => `${test} failed ${runs} times in a row for ${Math.round(spentMs / 60_000)} minutes`);
    console.error(`factory: ${failures.join(", ")}. Run one case alone with a short time limit, or ask through intercom.`);
  } catch {
    // Facts that cannot be read never change the command's exit code: it gets no hint.
  }
}

/** Who holds cores and who waits for them now. */
export async function lookCores(): Promise<CoresLook> {
  const { cores, reserved } = machineSettings();
  const bookings = await readBookings();
  return {
    cores,
    reserved,
    held: bookings.filter(isHeld).map(({ use, by, cores, pid, gotAt }) => ({ use, by, cores, pid, since: gotAt })),
    waiting: bookings.filter((booking) => !isHeld(booking)).map(({ use, by, pid, parentPid, askedAt }) => ({ use, by, pid, parentPid, since: askedAt })),
  };
}

/** Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now. */
export async function isWaitingForCores(pids: readonly number[]): Promise<boolean> {
  if (pids.length === 0) return false;
  const bookings = await readBookings();
  return bookings.some((booking) => !isHeld(booking) && (pids.includes(booking.pid) || pids.includes(booking.parentPid)));
}
