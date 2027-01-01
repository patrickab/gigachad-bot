/**
 * What the tests that run the factory's tasks and waves share: real git repos in a temp dir (never a model, never the
 * real `agent-worktree`). Helpers that need only base/ are in `base/base-test-kit.ts`, those that run an action in
 * `actions/actions-test-kit.ts`; this kit imports neither `core.ts` nor an action.
 *
 * - `useCoreFixture()`, called once at the top of a test file: its own scratch dir, a fresh case dir (`caseDir`) and
 *   environment per test, every runner stopped after each, the scratch dir removed after the file
 * - `setMachine`: the machine file of a test, for the cores and pi-slots it runs with; every case starts with one
 * - The helpers read the fixture of the file running (`caseDir`): call them only inside its tests
 * - `makeRepo`: a copy of a template repo, so two repos share their first commit
 * - `hangingThread`: an agent's thread on `fakePiEngine` that worked and now writes nothing
 * - A task at rest: `writeRestingTask` writes it without a process
 */
import { factoryHome } from "../base/home.ts";
import { loadDefaults } from "../base/settings.ts";
import { caseDigits, caseSerial, copyRepoTemplate, git, GIT_ENV, removeHome, restoreEnv, RUN, until } from "../base/base-test-kit.ts";
import { createHash } from "node:crypto";
import { afterAll, afterEach, beforeEach } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, realpathSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { HarnessId, ModelId } from "harness-bridge";
import type { CoderDone, EarlierFinding } from "agent-definitions/contracts";
import type { MachineSettings } from "machine-settings";
import type { TaskView } from "../answers.ts";
import { liveRunners, stopRunners } from "./launch.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { createPlanStore } from "../plan/plan-store.ts";
import type { AgentTable, PlanState, State, TaskAgents, WaveView } from "../answers.ts";
import { lastFactoryState } from "./session-inbox.ts";
import { handLockFile, lockFile, lockHeld, lockHolderPid } from "../base/lock.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import type { PiSlot } from "../pool/pi-slots.ts";
import { stopProcesses } from "../base/spawn.ts";
import { listTasks, writeTask, writeTaskStart, type TaskRecord } from "./tasks.ts";
import { stopWaveRunners, listWaves, planNameOf } from "../wave/wave-store.ts";
import { busyUntilAborted, fakePiPrompt, toolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { recordSessionThread, sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { transcriptItems } from "../agents/thread-transcript.ts";
import { connectEngine } from "../base/engine.ts";

export let scratch: string;
/** A PATH without any directory that holds `agent-worktree`. */
export let testPath: string;
export let caseDir: string;
let caseCount = 0;

/** As many pi-slots and reading folders as a test starts agents: a test runs the same on every machine. */
const TEST_FOLDERS = 64;

/** Points this process and what it starts to a machine file in `dir` that holds `settings`, with `TEST_FOLDERS` pi-slots unless they say otherwise. */
export function setMachine(settings: Partial<MachineSettings>, dir = caseDir): void {
  process.env.GIGACHAD_MACHINE_FILE = join(dir, "machine.yaml");
  writeFileSync(process.env.GIGACHAD_MACHINE_FILE, Bun.YAML.stringify({ agentSlots: TEST_FOLDERS, ...settings }));
}

/** Stops the runners of every wave and task of the factory home, as a case's cleanup does. */
export async function stopAllRunners(): Promise<void> {
  // Wave runners first: they would start tasks while the tasks' runners stop.
  for (const wave of await listWaves({ scope: "all" })) await stopWaveRunners(wave.declaration.id);
  for (const record of await listTasks()) await stopRunners(record);
}

/** Sets up the test file's fixture and registers its hooks; call once at the top of the file. */
export function useCoreFixture(): void {
  const savedEnv = { ...process.env };
  // A short name: the sockets of a case's processes lie deep below it (`MAX_TEMP_DIR_BYTES` of the preload).
  scratch = realpathSync(mkdtempSync(join(tmpdir(), "core-")));
  caseCount = 0;
  testPath = (savedEnv.PATH ?? "").split(":").filter((dir) => dir !== "" && !existsSync(join(dir, "agent-worktree"))).join(":");

  beforeEach(() => {
    caseDir = join(scratch, `case-${++caseCount}`);
    mkdirSync(caseDir);
    Object.assign(process.env, { PATH: testPath, HOME: scratch, PI_CODING_AGENT_DIR: join(caseDir, "agent"), MEMORY_STORE_ROOT: join(caseDir, "stores"), FACTORY_FAKE_PI_LOG: join(caseDir, "fake-pi.log"), FACTORY_READING_FOLDERS: String(TEST_FOLDERS), ...GIT_ENV });
    setMachine({});
    // Starting a task needs a factory models list; a test that wants none removes it.
    mkdirSync(join(caseDir, "agent", "factory"), { recursive: true });
    // With the models of defaults.yaml: a task without models of its own runs on them.
    writeFileSync(join(caseDir, "agent", "factory", "models.yaml"), Bun.YAML.stringify(["a/b", "c/d", ...Object.values(loadDefaults().models)]));
  });

  afterEach(async () => {
    await stopAllRunners();
    restoreEnv(savedEnv);
  });

  afterAll(() => removeHome(scratch));
}

/**
 * Stops the tool server of the test's home, which outlives the runners that started it. The lock's holder is read at
 * each look: a starter hands the lock to its server, and a runner still at work starts the next one. While this process
 * holds it, the look waits: it must not signal itself. A server killed, or ended while it still starts, leaves its lock
 * behind: a holder that no longer runs counts as stopped.
 */
export async function stopToolServer(): Promise<void> {
  const { lock } = toolServerPaths();
  await stopProcesses(async () => {
    let holder: number | null = null;
    await until(async () => (holder = await lockHolderPid(lock)) !== process.pid);
    return holder !== null && (await lockHeld(lock)) ? [holder] : [];
  }, "the tool server");
}

/** The state folder of the pi-slot or reading folder `slot`, beside its `slot.json`. */
export function folderStateDir(slot: PiSlot): string {
  const key = createHash("sha1").update(slot.id).digest("hex").slice(0, 12);
  const stateDirs = ["pi-slots", "reading-folders"].map((pool) => join(factoryHome(), pool, key));
  return stateDirs.find((dir) => existsSync(join(dir, "slot.json")))!;
}

/** Gives `session` a thread on the configured engine whose turn ran one tool and then hangs; answers the time of its last item. */
export async function hangingThread(session: AgentSession): Promise<string> {
  const engine = await connectEngine(() => {});
  if (engine === null) throw new Error("no engine: write fakePiEngine's agentsYaml to agentConfigPath() first");
  const agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
  const thread = (await engine.createSession({ agent, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace: caseDir })).id;
  mkdirSync(session.dir, { recursive: true });
  await recordSessionThread(session, thread);
  const prompt = fakePiPrompt(toolCall({ name: "bash", input: { command: "ls" }, output: "a.txt" }), busyUntilAborted());
  await engine.send(thread, { message: [{ type: "text", text: prompt }] });
  const lastItem = async () => (await transcriptItems(engine, thread)).at(-1);
  await until(async () => (await lastItem())?.type === "tool_result");
  return (await lastItem())!.at;
}

/** A repo on `main` with one commit, `factory.yaml` in it unless `withConfig` is false. */
export function makeRepo(withConfig = true, name = "repo"): string {
  const repo = join(caseDir, name);
  copyRepoTemplate(repo, `makeRepo ${withConfig}`, (template) => {
    writeFileSync(join(template, "a.txt"), "a\n");
    if (withConfig) writeFileSync(join(template, "factory.yaml"), "gates: []\n");
    git(template, "add", "-A");
    git(template, "commit", "--quiet", "-m", "init");
  });
  return repo;
}

export const stateOf = async (record: TaskRecord) => (await lastFactoryState(record.sessionDir, record.sessionId))?.state;

/**
 * A runner stand-in's script (`bun -e`): it ends at `$FACTORY_FAKE_RUNNER_END`, removing the lock `$FACTORY_FAKE_RUNNER_LOCK` it holds as
 * a runner does, or once the test's home is gone.
 */
const RUNNER_STAND_IN = `import { existsSync, readFileSync, rmSync } from "node:fs";
import { dirname } from "node:path";
const { FACTORY_FAKE_RUNNER_END: end, FACTORY_FAKE_RUNNER_LOCK: lock } = process.env;
while (!existsSync(end) && existsSync(dirname(end))) await Bun.sleep(20);
const isLockOwn = existsSync(lock) && readFileSync(lock, "utf8").startsWith(process.pid + " ");
if (isLockOwn) rmSync(lock);
process.exit(0);`;

/**
 * Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:
 * `liveWaveRunners` or `liveRunners` finds it. It ends once `$FACTORY_FAKE_RUNNER_END` exists, sending nothing but giving the lock
 * up (a killed one leaves it behind), or runs the given `script` (`bun -e`) instead.
 */
export async function runnerHolding(lock: string, id: string, env: Record<string, string | undefined>, script = RUNNER_STAND_IN): Promise<Bun.Subprocess> {
  await lockFile(lock, "a runner holds it");
  const child = Bun.spawn(["bun", "-e", script, id], { env: { ...env, FACTORY_FAKE_RUNNER_LOCK: lock } });
  await handLockFile(lock, child.pid);
  return child;
}

export const runnerEnded = async (record: TaskRecord) => (await liveRunners(record)).length === 0;

/** The messages the task's coder took, as its session records them, oldest first. */
export async function messagesTaken({ sessionDir, sessionId }: TaskRecord): Promise<string[]> {
  const entries = await sessionEntries(await sessionFile({ dir: sessionDir, id: sessionId }), "factory-message");
  return entries.map((entry) => (entry.data as { text: string }).text);
}

/** The record of a started task. */
export async function recordOf(view: TaskView): Promise<TaskRecord> {
  const record = (await listTasks()).find((task) => task.id === view.id);
  if (!record) throw new Error(`no record ${view.id}`);
  return record;
}

/** The state entry of a written session: `gates` is why a started task is left `blocked`. */
export const stateEntry = (state: State) => ({ type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:01.000Z", data: { state, round: 1, reason: state === "blocked" ? "gates" : "start" } });

/** The log entry of a hand-over of the coder; `value` over one with nothing done and nothing open. */
export const handOverEntry = (value: Partial<CoderDone>, timestamp = "2026-01-01T00:00:30.000Z") => ({
  type: "custom",
  customType: "factory-hand-over",
  timestamp,
  data: { id: crypto.randomUUID(), round: 1, value: { done: "", open_points: [], ...value } },
});

/** What a played reviewer says of the earlier findings its `prompt` lists for settling: each is settled, or none (`isSettled` false). */
export function playedSettlements(prompt: string, isSettled = true): EarlierFinding[] {
  const section = prompt.split("## Earlier findings to settle")[1]?.split("\n## ")[0] ?? "";
  const ids = [...section.matchAll(/^- \[.*?\(finding (\S+)\): /gm)].map((match) => match[1]!);
  return ids.map((finding) => ({ finding, is_settled: isSettled, reason: isSettled ? "it is fixed" : "x is still wrong" }));
}

/**
 * Writes a task as an ended runner left it, no process started: its branch at `main`, its session in `state`
 * (`running`: its runner died). `fields` override `fakeRecord`'s. A real runner can take it up.
 */
export async function writeRestingTask(repo: string, state: State = "blocked", fields: Partial<TaskRecord> = {}): Promise<TaskRecord> {
  const record = { ...fakeRecord(fields.id ?? crypto.randomUUID(), repo), ...fields };
  git(repo, "branch", record.branch, "main");
  await writeTaskStart(record.id, startCommandOf(record.id));
  await writeTask(record);
  writeSession(record, [
    { type: "session", version: 3, id: record.sessionId, cwd: repo },
    { ...TASK_ENTRY, data: { ...TASK_ENTRY.data, branch: record.branch } },
    stateEntry(state),
  ]);
  return record;
}

/** Fixed task ids of this run. */
export const ID_1 = `abc10000-${RUN}-4000-8000-000000000001`;
export const ID_2 = `abc20000-${RUN}-4000-8000-000000000002`;

/** The start command of the fake task `id`, for a case that has it read (`writeTaskStart`). */
export function startCommandOf(id: string): string {
  return `/factory start ${JSON.stringify({ request: "r", title: `feat: task ${id.slice(0, 8)}`, settings: TASK_ENTRY.data.settings, agents: TASK_AGENTS })}`;
}

export function fakeRecord(id: string, repo: string): TaskRecord {
  return {
    id,
    repo,
    branch: id,
    title: `feat: task ${id.slice(0, 8)}`,
    sessionId: `session-${id}`,
    sessionDir: join(caseDir, "sessions"),
    createdAt: `2026-01-01T00:00:0${id.at(-1)}.000Z`,
    tag: "team/a",
    plan: null,
    wave: null,
    origin: null,
  };
}

/** A session's first entry, as the plugin writes it: a state needs a task. */
/** The launches of a test task's agents. */
export const TASK_AGENTS: TaskAgents = { coder: { tier: "big", model: "test/coder", thinking: null } };

export const TASK_ENTRY = { type: "custom", customType: "factory-task", timestamp: "2026-01-01T00:00:00.000Z", data: { title: "feat: add b", mainBranch: "main", settings: { branch: "main", maxRounds: 2 }, agents: TASK_AGENTS } };

export function writeSession(record: TaskRecord, entries: object[]): string {
  mkdirSync(record.sessionDir, { recursive: true });
  const path = join(record.sessionDir, `2026-01-01T00-00-00-000Z_${record.sessionId}.jsonl`);
  writeFileSync(path, entries.map((entry) => `${JSON.stringify(entry)}\n`).join(""));
  return path;
}

/** The running test's wave id of series `series` (1-9), number `n`; its task ids `taskId(n)`. */
export const waveId = (series: number, n: number): string => `${series}0000000-${RUN}-4000-8000-${caseDigits(caseSerial() * 10 + n)}`;
export const taskId = (n: number): string => `abc${n}0000-${RUN}-4000-8000-${caseDigits(caseSerial() * 10 + n)}`;

/** A wave task as `waves.start` and `waves.add` take it. */
export const spec = (key: string, after: string[] = []) => ({ key, title: `feat: Task ${key}`, request: `do ${key}`, after });
/** A wave task as a `tasks` event stores it: `spec` with its task id. */
export const taskEntry = (key: string, after: string[] = []) => ({ ...spec(key, after), id: crypto.randomUUID() });
export const TAG = "factory/w1";

export const recordById = async (id: string | null) => {
  const record = (await listTasks()).find((task) => task.id === id);
  if (!record) throw new Error(`no task ${id}`);
  return record;
};
export const taskOf = (wave: WaveView, key: string) => {
  const task = wave.tasks.find((candidate) => candidate.key === key);
  if (!task) throw new Error(`no task ${key}`);
  return task;
};

/** The fake orchestrator's marker file: each turn holds until it exists (`FACTORY_FAKE_REVIEW_GATE`). */
export const reviewGate = () => join(caseDir, "orchestrator-gate");

export type Listing = { waves: WaveView[]; plans: { plan: string }[]; agents: AgentTable };

/** A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record. */
export async function startPlanStore(repo: string): Promise<PlanState> {
  return createPlanStore(repo, `plan-${crypto.randomUUID()}`, repo, undefined);
}

/** The fields of a seeded specification record; the record's defaults for the others (`repo` "": the brainstorm's own). */
export type SeededSpecification = { title: string; repo?: string; today?: string[]; requirements?: string[]; constraints?: string[]; from?: string[] };

/** The commit message a plan record needs for its plan to land. */
export const PLAN_COMMIT = { commit_title: "feat(planned): add the planned change", commit_body: "The repository lacked the change. The plan adds it." };

/**
 * A plan store of `repo` with its plan record, which holds `PLAN_COMMIT`, and `specifications` in `repo`'s brainstorm, as the approval leaves them;
 * `specificationIds` in the order given. Without specifications the record is unapproved: the approval refuses an
 * approved plan without any, and a final wave runs the approval (`landFinishedPlan`), which would note that refusal.
 */
export async function approvedPlanStore(repo: string, specifications: SeededSpecification[] = []): Promise<{ plan: PlanState; planId: string; specificationIds: string[] }> {
  const plan = await startPlanStore(repo);
  const brainstorm = await openBrainstorm(repo);
  const planName = planNameOf(plan.plan);
  const approved = specifications.length > 0 ? "yes" : "no";
  const record = await brainstorm.logs.plan.add({ plan_name: planName, approved, ...PLAN_COMMIT }, "user");
  const specificationIds: string[] = [];
  for (const specification of specifications) specificationIds.push((await brainstorm.logs.specification.add({ plan_name: planName, ...specification }, "user")).id);
  return { plan, planId: record.id, specificationIds };
}
