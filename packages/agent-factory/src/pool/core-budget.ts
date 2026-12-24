/**
 * The machine's one budget of cores for heavy commands (contract core-budget): a command waits until its cores are free,
 * then runs measured and limited to them.
 * - `claimsToStart` alone decides who may start: pure, over the machine's budget, what is held, who waits and how many
 *   browsers live.
 *   `wantedCores` alone decides how many cores a request wants, for a check or probe by `core-sizes.ts`
 * - State under `<factory home>/core-budget`: one file per booking in `bookings/`, waiting until it has a `gotAt`,
 *   `budget.lock`, under which every booking gets its cores, and `sizes.json` (`core-sizes.ts`). A booking whose process died counts no more
 * - A waiter starts itself, at its next look. Every process orders the waiters alike (`startable` sorts by id first),
 *   else two of the same age could each wait for the other
 * - A browser is counted, never booked: the units of `BROWSER_SLICE` (`base/control-group.ts`), read at every look, take
 *   cores from what commands can book, as many as `base/spawn.ts` limits them to, but always leave those of one suite
 * - `machine.yaml` is read at every look, so a waiter follows a changed file and fails on an invalid one
 * - A command inside a booked one (`FACTORY_SLOT_HELD` in the environment it would get) books nothing: waiting for cores
 *   its parent holds could deadlock
 * - Works with `base/machine-usage.ts`, which enforces the cores and records the wait as the command's `booking`
 */
import { randomUUID } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { readdir, readFile, rm } from "node:fs/promises";
import { constants } from "node:os";
import { join } from "node:path";
import { compile, int, obj, opt } from "@earendil-works/pi-schema";
import type { CommandUse, CoreBooking, MachineUsage } from "../answers.ts";
import { BROWSER_SLICE, sliceControlGroup, unitsInGroup } from "../base/control-group.ts";
import { procAlive, procStart, withLock } from "../base/lock.ts";
import { commandName, runMeasured, type MeasuredOptions } from "../base/machine-usage.ts";
import { runCommand, type CommandResult, type Exec } from "../base/run.ts";
import { factoryHome } from "../base/settings.ts";
import { CORES_PER_BROWSER, MAX_BROWSER_CORES } from "../base/spawn.ts";
import { checked, errorText, ifMissing, writeAtomic } from "../base/util.ts";
import { recordedSize } from "./core-sizes.ts";

export const TEST_JOBS_ENV = "FACTORY_TEST_JOBS";
export const SLOT_HELD_ENV = "FACTORY_SLOT_HELD";

/** How long a waiter may be overtaken: from then on nothing younger starts where that would delay it. */
export const OVERTAKING_LIMIT_MS = 10 * 60_000;
/** How often a waiting process looks again. */
const POLL_MS = 1000;
const LOCK_WAIT_MS = 60_000;

const DEFAULT_RESERVED_CORES = 4;
const DEFAULT_SUITE_CORES = 8;
const DEFAULT_SUITES = 2;

/** A browser is never booked. */
export type CoreRequest = { use: Exclude<CommandUse, "browser">; by: "merge" | "agent" };

export type MachineBudget = { cores: number; reserved: number; suiteCores: number; suites: number };

export type CoresLook = {
  cores: number;
  reserved: number;
  held: (CoreRequest & { cores: number; pid: number; since: string })[];
  waiting: (CoreRequest & { pid: number; parentPid: number; since: string })[];
  /** Live browsers and the cores counted for them. */
  browsers: { live: number; cores: number };
};

export type BookedOptions = Omit<MeasuredOptions, "use" | "cores" | "booking"> & {
  /** Turns true to end the wait: the command is answered as killed and never runs. */
  stop?: () => boolean;
  /** Called once, when the cores are held and before the command starts; never inside a booked command. */
  onBooked?: (booking: CoreBooking) => void;
  /** The control group whose units count as live browsers; default `BROWSER_SLICE`. */
  browserGroup?: string;
};

/** What the decision sees of a booking: the cores it holds, or wants while it waits. */
export type CoreClaim = CoreRequest & { cores: number; askedAt: string };

type Booking = CoreClaim & {
  id: string;
  pid: number;
  /** The start time of `pid`, which a reused pid never repeats. */
  processStart: string;
  parentPid: number;
  /** null: it waits. */
  gotAt: string | null;
};
type HeldBooking = Booking & { gotAt: string };

const KILLED: CommandResult = { exitCode: null, killed: true, timedOut: false, durationMs: 0, stdout: "", stdoutTruncated: false, output: "" };
const NOTHING_MEASURED: MachineUsage = { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null };

const machineFileValidator = compile(
  obj({
    cores: opt(int({ minimum: 1 })),
    reserved: opt(int({ minimum: 0 })),
    suiteCores: opt(int({ minimum: 1 })),
    suites: opt(int({ minimum: 1 })),
  }),
);

/** The budget `<factory home>/machine.yaml` sets, the defaults for what it leaves out. */
export function readMachineBudget(): MachineBudget {
  const path = join(factoryHome(), "machine.yaml");
  const defaults = { cores: navigator.hardwareConcurrency, reserved: DEFAULT_RESERVED_CORES, suiteCores: DEFAULT_SUITE_CORES, suites: DEFAULT_SUITES };
  if (!existsSync(path)) return defaults;
  return { ...defaults, ...checked(machineFileValidator, parseYaml(path) ?? {}, path) };
}

function parseYaml(path: string): unknown {
  try {
    return Bun.YAML.parse(readFileSync(path, "utf8"));
  } catch (error) {
    throw new Error(`${path}: ${errorText(error)}`);
  }
}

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

/** The cores live browsers take from commands: never so many that a suite could not start. */
function browserCores(budget: MachineBudget, liveBrowsers: number): number {
  const coresBesideOneSuite = Math.max(0, bookableCores(budget) - budget.suiteCores);
  return Math.min(CORES_PER_BROWSER * liveBrowsers, MAX_BROWSER_CORES, coresBesideOneSuite);
}

const countLiveBrowsers = (browserGroup: string): number => unitsInGroup(browserGroup)?.length ?? 0;

/**
 * The waiting claims that may start now, each with the cores it gets.
 * - Checks, then merges, then agents, the oldest first within each; one that cannot start lets the next ones pass
 * - Nothing passes a claim that waited longer than `OVERTAKING_LIMIT_MS` where that would delay it, unless it is older
 */
export function claimsToStart<Claim extends CoreClaim>(
  budget: MachineBudget,
  held: readonly CoreClaim[],
  waiting: readonly Claim[],
  nowMs: number,
  liveBrowsers: number,
): Claim[] {
  const commandCores = bookableCores(budget) - browserCores(budget, liveBrowsers);
  const queue = waiting.map((claim) => ({ ...claim, cores: Math.min(claim.cores, commandCores) })).sort(byTurn);
  const overdue = queue.filter((claim) => nowMs - askedMs(claim) > OVERTAKING_LIMIT_MS);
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

/** Whether `overdue` could start later than it can now if `claim` started before it. */
function delays(claim: CoreClaim, overdue: CoreClaim, held: readonly CoreClaim[], freeCores: number, budget: MachineBudget): boolean {
  const awaited = mustEndBefore(overdue, held, budget);
  const hasMoreToAwait = mustEndBefore(overdue, [...held, claim], budget).length > awaited.length;
  const freeCoresAtItsTurn = freeCores + sumCores(awaited);
  return hasMoreToAwait || claim.cores + overdue.cores > freeCoresAtItsTurn;
}

/** The held claims that must end before `claim` may start, however many cores are free; of the suites the smallest. */
function mustEndBefore(claim: CoreClaim, held: readonly CoreClaim[], budget: MachineBudget): CoreClaim[] {
  const excluding = held.filter((other) => isExcluding(claim, other));
  if (excluding.length > 0 || claim.use !== "suite") return excluding;
  const suites = held.filter(({ use }) => use === "suite").sort((a, b) => a.cores - b.cores);
  return suites.slice(0, Math.max(0, suites.length - budget.suites + 1));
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
  const cores = await wantedCores(request, command, readMachineBudget());
  return { ...request, id: randomUUID(), cores, askedAt: new Date().toISOString(), gotAt: null, pid: process.pid, processStart, parentPid: process.ppid };
}

/** `own` with the cores it may hold now, null when it must wait. */
async function startable(own: Booking, browserGroup: string): Promise<Booking | null> {
  const others = (await readBookings()).filter(({ id }) => id !== own.id);
  const waiting = [...others.filter((booking) => !isHeld(booking)), own].sort((a, b) => a.id.localeCompare(b.id));
  const starting = claimsToStart(readMachineBudget(), others.filter(isHeld), waiting, Date.now(), countLiveBrowsers(browserGroup));
  return starting.find(({ id }) => id === own.id) ?? null;
}

/** Holds the cores of `own` if it may start now. */
async function tryToHold(own: Booking, browserGroup: string): Promise<HeldBooking | null> {
  // A look without the lock first, so that the many looks of waiting processes never queue for it.
  if ((await startable(own, browserGroup)) === null) return null;
  return withLock(join(stateDir(), "budget.lock"), "the machine's core budget is busy", LOCK_WAIT_MS, async () => {
    const booking = await startable(own, browserGroup);
    if (booking === null) return null;
    const held = { ...booking, gotAt: new Date().toISOString() };
    await writeBooking(held);
    return held;
  });
}

/** Waits until the cores of `own` are held; null when `stop()` ended the wait. The caller removes the booking. */
async function waitForCores(own: Booking, stop: () => boolean, browserGroup: string): Promise<HeldBooking | null> {
  let isShownWaiting = false;
  while (!stop()) {
    const held = await tryToHold(own, browserGroup);
    if (held !== null) return held;
    if (!isShownWaiting) await writeBooking(own);
    isShownWaiting = true;
    await Bun.sleep(POLL_MS);
  }
  return null;
}

/** Runs `argv` measured on the cores of `request`, once they are free; at once and unbooked inside a booked command. */
export async function runBooked(argv: string[], request: CoreRequest, options: BookedOptions): Promise<CommandResult & { usage: MachineUsage }> {
  const { stop = () => false, onBooked, browserGroup = sliceControlGroup(BROWSER_SLICE), ...measuredOptions } = options;
  const isInsideBooked = Boolean({ ...process.env, ...options.env }[SLOT_HELD_ENV]);
  if (isInsideBooked) {
    const { command, subject, exec = runCommand, ...commandOptions } = measuredOptions;
    return { ...(await exec(argv, commandOptions)), usage: NOTHING_MEASURED };
  }
  // Named here for the fact too: a size is looked up by the name the runs are recorded under.
  const command = options.command ?? commandName(argv);
  const own = await newBooking(request, command);
  try {
    const held = await waitForCores(own, stop, browserGroup);
    if (held === null) return { ...KILLED, usage: NOTHING_MEASURED };
    const { cores, askedAt, gotAt } = held;
    const booking: CoreBooking = { cores, askedAt, gotAt };
    onBooked?.(booking);
    const env = { ...options.env, [TEST_JOBS_ENV]: String(cores), [SLOT_HELD_ENV]: "1" };
    return await runMeasured(argv, { ...measuredOptions, command, env, use: request.use, cores, booking });
  } finally {
    await removeBooking(own.id);
  }
}

/** `runBooked` for a command line, on this process's own streams and in `folder` (absent: the caller's): the command's exit code, 128 + the signal that ended it. */
export async function runBookedAttached(argv: string[], request: CoreRequest, folder?: string): Promise<number> {
  let signal = null as NodeJS.Signals | null;
  let child: ReturnType<typeof Bun.spawn> | null = null;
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
    const { exitCode } = await runBooked(argv, request, { cwd: folder ?? process.cwd(), env, exec: runAttached, stop: () => signal !== null });
    return exitCode ?? 128 + constants.signals[signal ?? "SIGTERM"];
  } finally {
    for (const name of signals) process.off(name, forward);
  }
}

/** Who holds cores, who waits for them and which browsers live now. */
export async function lookCores(browserGroup = sliceControlGroup(BROWSER_SLICE)): Promise<CoresLook> {
  const budget = readMachineBudget();
  const { cores, reserved } = budget;
  const liveBrowsers = countLiveBrowsers(browserGroup);
  const bookings = await readBookings();
  return {
    cores,
    reserved,
    held: bookings.filter(isHeld).map(({ use, by, cores, pid, gotAt }) => ({ use, by, cores, pid, since: gotAt })),
    waiting: bookings.filter((booking) => !isHeld(booking)).map(({ use, by, pid, parentPid, askedAt }) => ({ use, by, pid, parentPid, since: askedAt })),
    browsers: { live: liveBrowsers, cores: browserCores(budget, liveBrowsers) },
  };
}

/** Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now. */
export async function isWaitingForCores(pids: readonly number[]): Promise<boolean> {
  if (pids.length === 0) return false;
  const bookings = await readBookings();
  return bookings.some((booking) => !isHeld(booking) && (pids.includes(booking.pid) || pids.includes(booking.parentPid)));
}
