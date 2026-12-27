/**
 * Measures what a supervisor costs with the factory at a given root: builds a store of the size of a real one, runs
 * that root's notifier on it for a while and prints its looks, their CPU and the cost of listing all tasks. Then the
 * same for a session without work of its own, while the supervisor's work goes on.
 * With `idle`: what a factory with a single running task costs per minute instead (`measureIdle`).
 * Run: `bun scripts/measure-looks.ts [factory root] [seconds] [widget|no-widget|idle]`; default: this package, 120 s per
 * session (`idle`: 60 s), widget. A few seconds are a trial
 * - `widget`: the sessions draw the waves widget, as in a terminal; `no-widget`: they do not, as a thread supervisor
 * - `idle`: a `tasks.wait` on a tag for half the seconds on its own, then for the whole of them beside a supervisor's
 *   notifier (with the widget) and an open board's listings. Measured once their caches are filled
 *   - The coder is an engine thread served by a stand-in, a process of this file that speaks harness-bridge's wire on the
 *     socket where that root's views look for the engine. Its own cost is in no figure
 *   - It adds messages at a fixed rate and writes the session's activity marker with each (contract thread-activity),
 *     which a root of before that contract ignores
 *   - A whole read is a transcript read from its first item on. Bytes received over the engine's socket are not among the
 *     read ones, which the kernel counts for `read` calls only
 *   - The notifier looks once per 60 s here: a shorter run shows none of its looks
 *   - A release from before engine threads is refused: its wait never reads the thread
 * - Everything lies in a temporary home, removed at the end, also after SIGINT or SIGTERM. The environment is emptied but
 *   for `KEPT_ENV` before that root's modules load, and nothing is written unless its factory home lies in there
 * - Imports the measured root's own modules, so only what the oldest release measured exports too may be used here
 * - Starts no agent: every open task and wave is held by one idle process with the session ids of the tasks and the ids
 *   of the waves among its arguments, the factory's rule for a live runner (checked before the first look). Without it a
 *   look would retry them as interrupted, which launches agents
 * - The process that holds them waits on a pipe from this one, so it ends with it however that ends
 * - Records are written as files, with the start command inline; `scripts/migrate-task-starts.ts` of the root, where it
 *   exists, then rewrites them as a promotion does
 * - Every number of the store is fixed, so two roots are measured on the same store and the same activity. Sizes and
 *   the bursts of the transcripts follow a real store of December 2026
 * - The CPU of the looks is that of all child processes the notifier waited for. A look cut off by the end is in the CPU
 *   and in the count
 */
import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { appendFile, mkdir, rm, utimes, writeFile } from "node:fs/promises";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import type { HarnessId, ModelId, ModelRequest, SessionId, SessionSummary, TranscriptItem, TurnId } from "harness-bridge";
import { MODEL_REQUEST_METHODS, SESSION_METHODS, type SessionPageInput } from "../../harness-bridge/src/pi/wire/operations.ts";
import { defaultStateDir, servicePaths } from "../../harness-bridge/src/pi/wire/paths.ts";
import { CORE_METHODS, decodeFrameOrNull, encodeFrame, LineSplitter, PROTOCOL_VERSION, type ClientFrame, type ServiceInfo } from "../../harness-bridge/src/pi/wire/protocol.ts";
import { pageOf } from "../../harness-bridge/src/values.ts";
import type * as Home from "../src/base/home.ts";
import type * as Lock from "../src/base/lock.ts";
import type * as Notifier from "../src/actions/notifier.ts";
import type * as Launch from "../src/task/launch.ts";
import type * as Tasks from "../src/task/tasks.ts";
import type * as WaveKept from "../src/wave/wave-kept.ts";
import type * as WaveStore from "../src/wave/wave-store.ts";
import type * as WaveViews from "../src/wave/wave-views.ts";

const DEFAULT_SECONDS = 120;
const DEFAULT_IDLE_SECONDS = 60;
const IDLE = "idle";
const CHOICES = ["widget", "no-widget", IDLE];
const KEPT_ENV = ["PATH", "LANG", "TMPDIR", "USER"];
const MIGRATION = "scripts/migrate-task-starts.ts";

/** `runningTag`: the tag above those of the running tasks and waves. */
type StoreShape = { taskCount: number; waveCount: number; runningTaskCount: number; runningWaveCount: number; runningTag: string; hasThreadCoders: boolean };
const BUSY_STORE: StoreShape = { taskCount: 2500, waveCount: 530, runningTaskCount: 20, runningWaveCount: 4, runningTag: "measure", hasThreadCoders: false };
const IDLE_STORE: StoreShape = { taskCount: 3250, waveCount: 590, runningTaskCount: 1, runningWaveCount: 1, runningTag: "idle", hasThreadCoders: true };
const NEWS_COUNT = 4;
const LISTING_RUNS = 5;

const SUPERVISOR = "supervisor-session";
/** A session that never used the factory. */
const IDLE_SESSION = "idle-session";
/** Every so many-th final wave is the supervisor's, the others are spread over other sessions. */
const SUPERVISOR_WAVE_STEP = 9;
const OTHER_SESSION_COUNT = 9;
const REPO_COUNT = 5;

/** The 5 % steps of the length of a start command. */
const START_LENGTHS = [900, 1250, 1500, 1750, 2050, 2350, 2800, 3350, 4000, 4750, 5500, 6300, 7250, 8250, 9350, 11100, 13400, 16850, 20200, 23550];
const RUNNING_TRANSCRIPT_ENTRIES = 130;
const ENTRY_CHARS = 4000;
/** An agent writes the messages of a turn at once, then nothing until its next turn ends. */
const ENTRIES_PER_TURN = 4;
const MIN_TURN_SECONDS = 10;
const MAX_TURN_SECONDS = 40;
/** Multiples of it, taken modulo 1, spread evenly without a rhythm: chance that is the same in every run. */
const GOLDEN_RATIO = 0.618033988749895;

/** As first argument it starts the engine's stand-in (`playCoder`) in place of a measurement. */
const CODER_STAND_IN = "--coder-stand-in";
const CODER_THREAD = "measured-thread" as SessionId;
/** A real coder's thread holds 20 to 180 calls and results, the median about 50. */
const THREAD_CALL_COUNT = 60;
const CODER_CALL_SECONDS = 10;
/** The least time between two readings of an open board. */
const BOARD_LISTING_SECONDS = 10;
/** Lets the first poll of a started `tasks.wait` end. */
const WAIT_SETTLE_MS = 2_000;
const FIRST_THREAD_READ_TIMEOUT_MS = 30_000;

const HOUR_MS = 3_600_000;
/** `/proc/<pid>/stat` counts CPU time in these (USER_HZ, 100 on every Linux architecture bun runs on). */
const CLOCK_TICKS_PER_SECOND = 100;

type Factory = typeof Lock & typeof Home & typeof Launch & typeof Tasks & typeof WaveKept & typeof WaveStore & typeof WaveViews & typeof Notifier;
type StoredTask = { id: string; wave: string; origin: string; repo: string; sessionId: string; sessionDir: string; createdAt: string; request: string };
type Cost = { wallSeconds: number; cpuSeconds: number };

const at = (time: number): string => new Date(time).toISOString();
const uuid = (series: number, index: number): string => `${series}${String(index).padStart(7, "0")}-0000-4000-8000-000000000000`;
const range = (count: number): number[] => Array.from({ length: count }, (_, index) => index);
const filler = (length: number): string => "Keep the behaviour of the reader as it is.\n".repeat(Math.ceil(length / 43)).slice(0, length);

/** The home every process of the measurement works in, set as this process's environment. */
function enterScratchHome(): string {
  const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-measure-looks-")));
  const kept = Object.fromEntries(KEPT_ENV.flatMap((name) => (process.env[name] === undefined ? [] : [[name, process.env[name]]])));
  for (const name of Object.keys(process.env)) delete process.env[name];
  const homes = { HOME: join(scratch, "home"), PI_CODING_AGENT_DIR: join(scratch, "agent"), MEMORY_STORE_ROOT: join(scratch, "stores") };
  for (const home of Object.values(homes)) mkdirSync(home);
  mkdirSync(join(homes.PI_CODING_AGENT_DIR, "factory"));
  // The `bun` running this, not a version manager's shim: that one needs the real home.
  const path = `${dirname(process.execPath)}:${kept.PATH}`;
  Object.assign(process.env, kept, homes, { PATH: path, BUN_RUNTIME_TRANSPILER_CACHE_PATH: join(scratch, "bun-cache") });
  return scratch;
}

async function loadFactory(root: string, scratch: string): Promise<Factory> {
  // An older release has no `home.ts`: its `settings.ts` exports the paths.
  const homeModule = existsSync(join(root, "src", "base/home.ts")) ? "base/home.ts" : "base/settings.ts";
  // An older release has the notifier in `pi/`.
  const notifierModule = existsSync(join(root, "src", "actions/notifier.ts")) ? "actions/notifier.ts" : "pi/notifier.ts";
  const paths = ["base/lock.ts", homeModule, "task/launch.ts", "task/tasks.ts", "wave/wave-kept.ts", "wave/wave-store.ts", "wave/wave-views.ts", notifierModule];
  const modules = await Promise.all(paths.map((path) => import(join(root, "src", path)) as Promise<object>));
  // SAFETY: the modules named above, in the types this file imports.
  const factory = Object.assign({}, ...modules) as Factory;
  if (!factory.factoryHome().startsWith(`${scratch}/`)) throw new Error(`the factory at ${root} would work in ${factory.factoryHome()}, expected a home below ${scratch}`);
  return factory;
}

/** Runs `argv` to its end and answers its output; a failure throws with its stderr. */
async function run(argv: string[]): Promise<{ stdout: string; cost: Cost }> {
  const startedAt = performance.now();
  const child = Bun.spawn(argv, { cwd: process.env.HOME, env: process.env, stdin: "ignore", stdout: "pipe", stderr: "pipe" });
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  if (exitCode !== 0) throw new Error(`${argv.join(" ")} exited ${exitCode}: ${stderr.trim()}`);
  const cpuMicroseconds = Number(child.resourceUsage()?.cpuTime.total ?? 0);
  return { stdout, cost: { wallSeconds: (performance.now() - startedAt) / 1000, cpuSeconds: cpuMicroseconds / 1e6 } };
}

/** Mean cost of `LISTING_RUNS` runs of `argv`, after one that fills the caches a store in use has. */
async function meanCost(argv: string[]): Promise<Cost> {
  await run(argv);
  const costs: Cost[] = [];
  for (const _run of range(LISTING_RUNS)) costs.push((await run(argv)).cost);
  const mean = (key: keyof Cost) => costs.reduce((sum, cost) => sum + cost[key], 0) / costs.length;
  return { wallSeconds: mean("wallSeconds"), cpuSeconds: mean("cpuSeconds") };
}

const transcriptPath = (task: StoredTask): string => join(task.sessionDir, `2026-01-01T00-00-00-000Z_${task.sessionId}.jsonl`);
const jsonLines = (entries: object[]): string => entries.map((entry) => `${JSON.stringify(entry)}\n`).join("");
const settings = { branch: "main", maxRounds: 2 };
const agents = { coder: { tier: "big", model: "test/coder", thinking: null } };

function stateEntry(state: string, reason: string, time: number): object {
  return { type: "custom", customType: "factory-state", timestamp: at(time), data: { state, round: 1, reason } };
}

/** `count` messages of a working agent: tool calls and their results in turn, so its turn stays open. */
function workEntries(count: number, time: number): object[] {
  const usage = { input: 100, output: 200, cacheRead: 50_000, cacheWrite: 1000, totalTokens: 51_300, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0.01 } };
  const call = { role: "assistant", content: [{ type: "toolCall", id: "call", name: "bash", arguments: { command: filler(ENTRY_CHARS) } }], usage, stopReason: "toolUse" };
  const result = { role: "toolResult", toolCallId: "call", toolName: "bash", content: [{ type: "text", text: filler(ENTRY_CHARS) }], isError: false };
  return range(count).map((index) => ({ type: "message", timestamp: at(time), message: index % 2 === 0 ? call : result }));
}

/** Writes the record of `task` with its start command inline, and its transcript: at work (a thread's is the engine's), or finished long ago. */
async function writeStoredTask(factory: Factory, shape: StoreShape, task: StoredTask, isRunning: boolean): Promise<void> {
  const { request, ...fields } = task;
  const title = `feat: task ${task.id.slice(0, 8)}`;
  const start = `/factory start ${JSON.stringify({ request, title, settings, agents })}`;
  const record = { ...fields, branch: `task-${task.id}`, title, tag: `${isRunning ? shape.runningTag : "measure"}/task`, plan: null, start };
  const createdAt = Date.parse(task.createdAt);
  const isThread = isRunning && shape.hasThreadCoders;
  const runningEntries = isThread ? [] : workEntries(RUNNING_TRANSCRIPT_ENTRIES, createdAt);
  const entries = [
    { type: "session", version: 3, id: task.sessionId, timestamp: task.createdAt, cwd: task.repo },
    { type: "custom", customType: "factory-task", timestamp: task.createdAt, data: { mainBranch: "main", settings, agents } },
    { type: "custom", customType: "factory-round", timestamp: task.createdAt, data: { round: 1, trigger: "start" } },
    stateEntry("running", "start", createdAt),
    ...(isRunning ? runningEntries : [stateEntry("done", "merged", createdAt + HOUR_MS / 2)]),
  ];
  await mkdir(task.sessionDir, { recursive: true });
  await writeFile(transcriptPath(task), jsonLines(entries));
  if (isThread) {
    // A thread's work never touches its session's file.
    await utimes(transcriptPath(task), createdAt / 1000, createdAt / 1000);
    await writeFile(join(task.sessionDir, "thread.json"), JSON.stringify({ [task.sessionId]: [CODER_THREAD] }));
  }
  await writeFile(join(factory.tasksDir(), `${task.id}.json`), `${JSON.stringify(record, null, 2)}\n`);
}

/** Writes wave `index` with `taskIds`; answers its tasks. The last waves are the supervisor's open ones, the others ended one per hour. */
async function writeStoredWave(factory: Factory, shape: StoreShape, scratch: string, index: number, taskIds: readonly string[]): Promise<StoredTask[]> {
  const id = uuid(1, index);
  const isRunning = index >= shape.waveCount - shape.runningWaveCount;
  const isSupervisors = isRunning || index % SUPERVISOR_WAVE_STEP === 0;
  const origin = isSupervisors ? SUPERVISOR : `session-${index % OTHER_SESSION_COUNT}`;
  const repo = join(scratch, `repo-${isSupervisors ? 0 : index % REPO_COUNT}`);
  const endedAt = Date.now() - (index + 1) * HOUR_MS;
  const createdAt = at(isRunning ? Date.now() - HOUR_MS : endedAt - HOUR_MS);
  const sessionDir = join(factory.waveDir(id), "sessions");
  const tasks = taskIds.map((taskId): StoredTask => {
    const length = START_LENGTHS[Number(taskId.slice(1, 8)) % START_LENGTHS.length];
    return { id: taskId, wave: id, origin, repo, sessionId: `session-${taskId}`, sessionDir, createdAt, request: filler(length) };
  });

  await factory.createWave({ id, repo, tag: `${isRunning ? shape.runningTag : "measure"}/wave`, plan: null, title: `Wave ${index}`, branch: `wave-${index}`, target: "main", base: "0".repeat(40), origin, createdAt, overrides: {} });
  for (const task of tasks) await writeStoredTask(factory, shape, task, isRunning);
  await factory.appendWaveEvents(id, [
    { at: createdAt, kind: "tasks", tasks: tasks.map((task) => ({ id: task.id, key: task.id, title: task.id, request: task.request, after: [] })) },
    ...tasks.map((task) => ({ at: createdAt, kind: "task" as const, key: task.id, taskId: task.id, sessionId: task.sessionId })),
  ]);
  if (isRunning) return tasks;

  await factory.appendWaveEvent(id, { at: at(endedAt), kind: "stage", stage: "merged", reason: null });
  // Without its kept record each look would compute a final wave of the supervisor again; the runner of a real one writes it.
  if (isSupervisors) await factory.appendWaveEvent(id, { at: at(endedAt), kind: "kept", ...(await factory.keptOf(await factory.lookWave(id, []))) });
  return tasks;
}

/** Fills the store and answers its running tasks. */
async function buildStore(factory: Factory, shape: StoreShape, scratch: string, signal: AbortSignal): Promise<StoredTask[]> {
  await mkdir(factory.tasksDir(), { recursive: true });
  const { taskCount, waveCount, runningWaveCount } = shape;
  const finalWaveCount = waveCount - runningWaveCount;
  const finalTaskCount = taskCount - shape.runningTaskCount;
  const waveOf = (task: number) => (task < finalTaskCount ? task % finalWaveCount : finalWaveCount + (task % runningWaveCount));
  const tasksByWave = Map.groupBy(range(taskCount), waveOf);
  const runningTasks: StoredTask[] = [];
  for (const wave of range(waveCount)) {
    signal.throwIfAborted();
    const writtenTasks = await writeStoredWave(factory, shape, scratch, wave, (tasksByWave.get(wave) ?? []).map((task) => uuid(2, task)));
    if (wave >= finalWaveCount) runningTasks.push(...writtenTasks);
  }
  return runningTasks;
}

/** One idle process that is the live runner of `tasks` and their waves; it ends when its stdin closes. */
async function holdLocks(factory: Factory, tasks: readonly StoredTask[]): Promise<Bun.Subprocess<"pipe", "ignore", "inherit">> {
  const waves = [...new Set(tasks.map((task) => task.wave))];
  const holder = Bun.spawn(["sh", "-c", "read -r _", "runner", ...waves, ...tasks.map((task) => task.sessionId)], { stdin: "pipe", stdout: "ignore", stderr: "inherit" });
  const owner = `${holder.pid} ${await factory.procStart(holder.pid)}\n`;
  const locks = [...waves.map(factory.waveLockPath), ...tasks.map((task) => factory.taskLockPath(task.id))];
  await Promise.all(locks.map((lock) => writeFile(lock, owner)));
  const runners = [...(await Promise.all(waves.map(factory.liveWaveRunners))), ...(await Promise.all(tasks.map(factory.liveRunners)))];
  if (runners.some((pids) => pids.length === 0)) throw new Error("this factory does not take the idle process for the runner of the open work: a look would start agents");
  return holder;
}

/** What happens to the running tasks within `seconds`, in order: turns of their agents, and `NEWS_COUNT` of them blocking. */
function plannedActivity(tasks: readonly StoredTask[], seconds: number): { second: number; task: StoredTask; isNews: boolean }[] {
  const news = tasks.slice(0, NEWS_COUNT).map((task, index) => ({ second: (seconds * (index + 1)) / (NEWS_COUNT + 1), task, isNews: true }));
  let drawn = 0;
  const nextFraction = () => (++drawn * GOLDEN_RATIO) % 1;
  const turns = tasks.flatMap((task, index) => {
    const end = news[index]?.second ?? seconds;
    const nextPause = () => MIN_TURN_SECONDS + nextFraction() * (MAX_TURN_SECONDS - MIN_TURN_SECONDS);
    const turnSeconds: number[] = [];
    for (let second = nextFraction() * MAX_TURN_SECONDS; second < end; second += nextPause()) turnSeconds.push(second);
    return turnSeconds.map((second) => ({ second, task, isNews: false }));
  });
  return [...turns, ...news].sort((a, b) => a.second - b.second);
}

/** Blocks `task` as its runner does: the state, the marker that tells of it (a release without it ignores the name), the lock let go. */
async function recordNews(factory: Factory, task: StoredTask): Promise<void> {
  await appendFile(transcriptPath(task), jsonLines([stateEntry("blocked", "gates", Date.now())]));
  await writeFile(join(factory.tasksDir(), `${task.id}.changed`), "");
  await rm(factory.taskLockPath(task.id));
}

/** Answers a clock that starts now: its promise resolves once it is `second`. */
function startClock(signal: AbortSignal): (second: number) => Promise<void> {
  const startedAt = performance.now();
  return (second) => sleep(Math.max(0, startedAt + second * 1000 - performance.now()), undefined, { signal });
}

async function playActivity(factory: Factory, tasks: readonly StoredTask[], seconds: number, signal: AbortSignal): Promise<void> {
  const untilSecond = startClock(signal);
  for (const { second, task, isNews } of plannedActivity(tasks, seconds)) {
    await untilSecond(second);
    if (isNews) await recordNews(factory, task);
    else await appendFile(transcriptPath(task), jsonLines(workEntries(ENTRIES_PER_TURN, Date.now())));
  }
  await untilSecond(seconds);
}

/** The CPU seconds of the process `pid` and of all child processes it has waited for, theirs included. */
async function cpuSecondsOf(pid: number): Promise<{ own: number; reapedChildren: number }> {
  const stat = await Bun.file(`/proc/${pid}/stat`).text();
  // After the name in parentheses, which may hold spaces: `utime`, `stime`, `cutime` and `cstime` are the 12th to 15th field.
  const ticks = stat.slice(stat.lastIndexOf(")") + 2).split(" ").slice(11, 15).map(Number);
  const [user, system, childrenUser, childrenSystem] = ticks;
  return { own: (user + system) / CLOCK_TICKS_PER_SECOND, reapedChildren: (childrenUser + childrenSystem) / CLOCK_TICKS_PER_SECOND };
}

type MeasuredNotifier = { stop(): Promise<void>; look(): Promise<void>; lookCount(): number; failures: unknown[]; noticeKeys: string[] };

/** Starts the notifier of the session `origin`. Its `stop` ends with the look under way. */
function startNotifier(factory: Factory, scratch: string, origin: string, hasWidget: boolean): MeasuredNotifier {
  const failures: unknown[] = [];
  const noticeKeys: string[] = [];
  let lookCount = 0;
  const notifier = factory.startNotifier({
    origin,
    repo: join(scratch, "repo-0"),
    send: (_text, notice) => void noticeKeys.push(notice.key, ...(notice.covers ?? [])),
    // Asked once at the start of every look, drawn or not.
    isTaskSession: () => {
      lookCount++;
      return false;
    },
    onError: (error) => failures.push(error),
    onWaves: hasWidget ? () => undefined : undefined,
    lastTurnAt: null,
  });
  const stop = async () => {
    await notifier.stop();
    // The notifier's own `stop` gives up on a slow look; this one joins it, so no child outlives the store.
    await notifier.look();
  };
  return { stop, look: notifier.look, lookCount: () => lookCount, failures, noticeKeys };
}

function assertNoFailedLooks({ failures }: MeasuredNotifier): void {
  if (failures.length > 0) throw new Error(`${failures.length} calls of the notifier failed, the first: ${String(failures[0])}`);
}

type LookFigures = { lookCount: number; childCpuSeconds: number; ownCpuSeconds: number; toldNewsCount: number };

/** Runs the notifier of the session `origin` for `seconds` while the running `tasks` work; a failed look throws, it cost something else. */
async function measureLooks(factory: Factory, scratch: string, origin: string, tasks: readonly StoredTask[], seconds: number, hasWidget: boolean, signal: AbortSignal): Promise<LookFigures> {
  const before = await cpuSecondsOf(process.pid);
  const notifier = startNotifier(factory, scratch, origin, hasWidget);
  try {
    await playActivity(factory, tasks, seconds, signal);
  } finally {
    await notifier.stop();
  }
  assertNoFailedLooks(notifier);
  const after = await cpuSecondsOf(process.pid);
  const isTold = (task: StoredTask) => notifier.noticeKeys.some((key) => key.includes(task.id));
  return {
    lookCount: notifier.lookCount(),
    childCpuSeconds: after.reapedChildren - before.reapedChildren,
    ownCpuSeconds: after.own - before.own,
    toldNewsCount: tasks.slice(0, NEWS_COUNT).filter(isTold).length,
  };
}

function printLooks(session: string, seconds: number, looks: LookFigures): void {
  console.log(`${session}:`);
  console.log(`  looks in ${seconds} s: ${looks.lookCount}`);
  const cpuPerLook = Math.round((looks.childCpuSeconds * 1000) / looks.lookCount);
  console.log(`  CPU of the looks: ${looks.childCpuSeconds.toFixed(1)} s in their processes (${cpuPerLook} ms per look), ${looks.ownCpuSeconds.toFixed(1)} s in the notifier's (writing the transcripts included)`);
  console.log(`  news told: ${looks.toldNewsCount} of ${NEWS_COUNT}`);
}

const costText = ({ wallSeconds, cpuSeconds }: Cost): string => `${wallSeconds.toFixed(2)} s, ${cpuSeconds.toFixed(2)} s CPU`;

/** The thread of a coder at work and its model requests: one turn, still open. */
class CoderThread {
  readonly #turn = "measured-turn" as TurnId;
  readonly items: TranscriptItem[] = [];
  readonly requests: ModelRequest[] = [];

  constructor() {
    const startedAt = Date.now() - THREAD_CALL_COUNT * CODER_CALL_SECONDS * 1000;
    this.items.push({ id: "request", turn: this.#turn, at: at(startedAt), type: "user", content: [{ type: "text", text: filler(ENTRY_CHARS) }] });
    for (const index of range(THREAD_CALL_COUNT)) this.addCall(startedAt + (index + 1) * CODER_CALL_SECONDS * 1000);
  }

  /** Adds a tool call and its result, which came at `endedAt` (ms). */
  addCall(endedAt: number): void {
    const turn = this.#turn;
    const callId = `call-${this.requests.length}`;
    const [requestedAt, calledAt] = [at(endedAt - 2000), at(endedAt - 1000)];
    this.items.push(
      { id: callId, turn, at: calledAt, type: "tool_call", callId, name: "bash", input: { command: filler(ENTRY_CHARS) } },
      { id: `${callId}-result`, turn, at: at(endedAt), type: "tool_result", callId, output: filler(ENTRY_CHARS), isError: false },
    );
    const usage = { inputTokens: 100, outputTokens: 200, cacheReadTokens: 50_000, cacheWriteTokens: 1000, costUsd: 0.01 };
    this.requests.push({ turn, model: agents.coder.model as ModelId, startedAt: requestedAt, endedAt: calledAt, usage, costsUsd: null, callIds: [callId], outcome: "tool_calls" });
  }

  summary(): SessionSummary {
    const { items } = this;
    return {
      id: CODER_THREAD, harness: "pi-bare" as HarnessId, model: agents.coder.model as ModelId, thinking: null, workspace: "/", isReadOnly: false, title: "Measured coder",
      createdAt: items[0].at, updatedAt: items.at(-1)!.at, status: "running", archived: false, pinned: false, visibility: "listed",
    };
  }
}

/**
 * The engine's stand-in: serves the thread of a running coder on the socket of the engine of `agentDir` until stdin
 * closes, and prints one character per whole read of it.
 */
async function playCoder(agentDir: string, activityMarker: string): Promise<void> {
  const { socket: socketPath } = servicePaths(defaultStateDir(agentDir));
  if (!socketPath.startsWith(`${agentDir}/`)) throw new Error(`the engine's socket would be ${socketPath}, outside the scratch home: set a shorter TMPDIR`);
  const thread = new CoderThread();
  const handlers: Record<string, (input: SessionPageInput) => unknown> = {
    [CORE_METHODS.hello]: (): ServiceInfo => ({ protocolVersion: PROTOCOL_VERSION, pid: process.pid, agentDir, methods: Object.keys(handlers) }),
    [SESSION_METHODS.getSession]: () => thread.summary(),
    [MODEL_REQUEST_METHODS.modelRequests]: (page) => pageOf(thread.requests, page),
    [SESSION_METHODS.transcript]: (page) => {
      if (Number(page.cursor ?? 0) === 0) process.stdout.write(".");
      return pageOf(thread.items, page);
    },
  };
  const server = createServer((socket) => {
    const lines = new LineSplitter();
    socket.setEncoding("utf8");
    socket.on("data", (chunk: string) => {
      for (const line of lines.push(chunk)) {
        const frame = decodeFrameOrNull<ClientFrame>(line);
        // A client calls listed methods only. This ends the stand-in and with it the measurement.
        if (frame?.kind !== "call") throw new Error(`the engine's stand-in answers calls only, got ${line.slice(0, 200)}`);
        socket.write(encodeFrame({ kind: "result", id: frame.id, output: handlers[frame.method](frame.input as SessionPageInput) }));
      }
    });
    // A client killed at the end of the measurement.
    socket.on("error", () => socket.destroy());
  });
  mkdirSync(dirname(socketPath), { recursive: true });
  mkdirSync(dirname(activityMarker), { recursive: true });
  await writeFile(activityMarker, "");
  server.listen(socketPath);
  setInterval(() => {
    thread.addCall(Date.now());
    writeFileSync(activityMarker, "");
  }, CODER_CALL_SECONDS * 1000);
  await Bun.stdin.text();
  process.exit(0);
}

type PlayedCoder = { process: Bun.Subprocess<"pipe", "pipe", "inherit">; wholeReadCount(): number };

function startCoder(factory: Factory, task: StoredTask): PlayedCoder {
  const activityMarker = join(factory.factoryHome(), "thread-activity", task.sessionId);
  const argv = [process.execPath, import.meta.path, CODER_STAND_IN, dirname(factory.factoryHome()), activityMarker];
  const child = Bun.spawn(argv, { env: process.env, stdin: "pipe", stdout: "pipe", stderr: "inherit" });
  let wholeReadCount = 0;
  const countReads = async () => {
    for await (const characters of child.stdout) wholeReadCount += characters.length;
  };
  void countReads();
  return { process: child, wholeReadCount: () => wholeReadCount };
}

type Usage = { cpuSeconds: number; readCalls: number; readBytes: number; wholeThreadReads: number };

/** What the processes `pids` and the children they waited for used so far, and the whole reads of the coder's thread. */
async function usageOf(pids: readonly number[], coder: PlayedCoder): Promise<Usage> {
  const usage: Usage = { cpuSeconds: 0, readCalls: 0, readBytes: 0, wholeThreadReads: coder.wholeReadCount() };
  for (const pid of pids) {
    const { own, reapedChildren } = await cpuSecondsOf(pid);
    // Of the process and, as its CPU time, of the children it waited for.
    const io = await Bun.file(`/proc/${pid}/io`).text();
    const counterOf = (name: string) => Number(new RegExp(`^${name}: (\\d+)$`, "m").exec(io)![1]);
    usage.cpuSeconds += own + reapedChildren;
    usage.readCalls += counterOf("syscr");
    usage.readBytes += counterOf("rchar");
  }
  return usage;
}

/** What `pids` use per minute while `activity` runs. */
async function usagePerMinute(pids: readonly number[], coder: PlayedCoder, activity: () => Promise<void>): Promise<Usage> {
  const startedAt = performance.now();
  const before = await usageOf(pids, coder);
  await activity();
  const after = await usageOf(pids, coder);
  const minutes = (performance.now() - startedAt) / 60_000;
  const perMinute = (key: keyof Usage) => (after[key] - before[key]) / minutes;
  return { cpuSeconds: perMinute("cpuSeconds"), readCalls: perMinute("readCalls"), readBytes: perMinute("readBytes"), wholeThreadReads: perMinute("wholeThreadReads") };
}

function printUsage(who: string, { cpuSeconds, readCalls, readBytes, wholeThreadReads }: Usage): void {
  console.log(`${who}, per minute:`);
  console.log(`  CPU: ${cpuSeconds.toFixed(2)} s`);
  console.log(`  read calls: ${Math.round(readCalls)}`);
  console.log(`  bytes read: ${(readBytes / 1e6).toFixed(1)} MB`);
  console.log(`  whole engine threads read: ${wholeThreadReads.toFixed(1)}`);
}

/** Resolves once the started `tasks.wait` has read the coder's thread: from then on it polls. */
async function firstThreadRead(coder: PlayedCoder, signal: AbortSignal): Promise<void> {
  const deadline = Date.now() + FIRST_THREAD_READ_TIMEOUT_MS;
  while (coder.wholeReadCount() === 0) {
    if (Date.now() > deadline) throw new Error("tasks.wait never read the coder's thread: this factory does not reach the engine's stand-in");
    await sleep(100, undefined, { signal });
  }
  await sleep(WAIT_SETTLE_MS, undefined, { signal });
}

/**
 * Measures a factory with one running task, whose coder is an engine thread: a `tasks.wait` on its tag for half of
 * `seconds`, then for `seconds` the same wait beside the supervisor's notifier and an open board.
 */
async function measureIdle(root: string, factory: Factory, scratch: string, task: StoredTask, seconds: number, signal: AbortSignal): Promise<void> {
  const cli = [process.execPath, join(root, "src/cli.ts")];
  const listBoard = async () => {
    const lists = { "tasks.list": { repo: task.repo }, "waves.list": { repo: task.repo, parts: ["waves"] } };
    await Promise.all(Object.entries(lists).map(([action, params]) => run([...cli, action, JSON.stringify(params), "--call"])));
  };
  const keepListingBoard = async () => {
    const untilSecond = startClock(signal);
    for (let second = 0; second < seconds; second += BOARD_LISTING_SECONDS) {
      await untilSecond(second);
      await listBoard();
    }
    await untilSecond(seconds);
  };

  const coder = startCoder(factory, task);
  const waitParams = { tag: IDLE_STORE.runningTag, timeoutMs: Math.ceil(seconds * 2 + 60) * 1000 };
  const wait = Bun.spawn([...cli, "tasks.wait", JSON.stringify(waitParams), "--call"], { cwd: process.env.HOME, env: process.env, stdin: "ignore", stdout: "ignore", stderr: "inherit" });
  try {
    await firstThreadRead(coder, signal);
    const aloneSeconds = seconds / 2;
    const aloneUsage = await usagePerMinute([wait.pid], coder, () => sleep(aloneSeconds * 1000, undefined, { signal }));
    printUsage(`tasks.wait on its own (${aloneSeconds} s)`, aloneUsage);

    const notifier = startNotifier(factory, scratch, SUPERVISOR, true);
    try {
      await notifier.look();
      await listBoard();
      const lookCountBefore = notifier.lookCount();
      const togetherUsage = await usagePerMinute([wait.pid, process.pid], coder, async () => {
        await keepListingBoard();
        await notifier.stop();
      });
      assertNoFailedLooks(notifier);
      printUsage(`tasks.wait, the notifier and the board together (${seconds} s)`, togetherUsage);
      console.log(`  looks of the notifier in ${seconds} s: ${notifier.lookCount() - lookCountBefore}`);
    } finally {
      await notifier.stop();
    }
    if (wait.exitCode !== null || coder.process.exitCode !== null) throw new Error("tasks.wait or the engine's stand-in ended before the measurement did");
  } finally {
    wait.kill();
    coder.process.stdin.end();
    await Promise.all([wait.exited, coder.process.exited]);
  }
}

/** Builds the store of `shape` for the factory at `root` and has `measureOn` measure on it while its running tasks are held. */
async function withStore(root: string, shape: StoreShape, scratch: string, signal: AbortSignal, measureOn: (factory: Factory, tasks: StoredTask[]) => Promise<void>): Promise<void> {
  const factory = await loadFactory(root, scratch);
  await run(["git", "init", "--quiet", join(scratch, "repo-0")]);
  const tasks = await buildStore(factory, shape, scratch, signal);
  const holder = await holdLocks(factory, tasks);
  try {
    console.log(`factory root: ${root}`);
    console.log(`store: ${shape.taskCount} tasks, ${shape.waveCount} waves, ${tasks.length} running, all of one session`);
    const migration = join(root, MIGRATION);
    const migrated = (await Bun.file(migration).exists()) ? (await run([process.execPath, migration])).stdout.trim() : "none in this root, start commands stay inline";
    console.log(`migration: ${migrated}`);
    signal.throwIfAborted();
    await measureOn(factory, tasks);
  } finally {
    holder.stdin.end();
    await holder.exited;
  }
}

async function measureBusy(root: string, factory: Factory, scratch: string, tasks: readonly StoredTask[], seconds: number, hasWidget: boolean, signal: AbortSignal): Promise<void> {
  console.log(`sessions: ${hasWidget ? "with" : "without"} the waves widget, ${NEWS_COUNT} running tasks record news`);
  const readRecords = `await (await import(${JSON.stringify(join(root, "src/task/tasks.ts"))})).listTasks()`;
  console.log(`reading all task records (a new process): ${costText(await meanCost([process.execPath, "-e", readRecords]))}`);
  console.log(`factory tasks.list: ${costText(await meanCost([process.execPath, join(root, "src/cli.ts"), "tasks.list"]))}`);
  signal.throwIfAborted();

  printLooks("the supervisor", seconds, await measureLooks(factory, scratch, SUPERVISOR, tasks, seconds, hasWidget, signal));
  // The first tasks are blocked by now: the next ones record the news of this run.
  printLooks("a session without own work", seconds, await measureLooks(factory, scratch, IDLE_SESSION, tasks.slice(NEWS_COUNT), seconds, hasWidget, signal));
}

async function main([rootArgument, secondsArgument, choice = "widget"]: string[]): Promise<void> {
  const root = resolve(rootArgument ?? join(import.meta.dir, ".."));
  const isIdle = choice === IDLE;
  const seconds = Number(secondsArgument ?? (isIdle ? DEFAULT_IDLE_SECONDS : DEFAULT_SECONDS));
  if (!(seconds > 0)) throw new Error(`the duration must be a positive number of seconds, got ${secondsArgument}`);
  if (!CHOICES.includes(choice)) throw new Error(`the third argument must be ${CHOICES.join(" or ")}, got ${choice}`);

  const interruption = new AbortController();
  const { signal } = interruption;
  // `on`, not `once`: a library the factory loads ends the process when it finds no other listener left.
  for (const name of ["SIGINT", "SIGTERM"] as const) process.on(name, () => interruption.abort(new Error(`stopped by ${name}`)));
  const scratch = enterScratchHome();
  try {
    if (isIdle) await withStore(root, IDLE_STORE, scratch, signal, (factory, [task]) => measureIdle(root, factory, scratch, task, seconds, signal));
    else await withStore(root, BUSY_STORE, scratch, signal, (factory, tasks) => measureBusy(root, factory, scratch, tasks, seconds, choice === "widget", signal));
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}

const [firstArgument, ...otherArguments] = process.argv.slice(2);
if (firstArgument === CODER_STAND_IN) await playCoder(otherArguments[0], otherArguments[1]);
else await main(process.argv.slice(2));
