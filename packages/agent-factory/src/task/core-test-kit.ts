/**
 * What the tests that run the factory's processes share: real git repos in a temp dir (never a model, never the real
 * `agent-worktree`).
 *
 * - `useCoreFixture()`, called once at the top of a test file: its own scratch dir, a fresh case dir (`caseDir`) and
 *   environment per test, every runner stopped after each, the scratch dir removed after the file
 * - `setMachine`: the machine file of a test, for the cores and pi-slots it runs with; every case starts with one
 * - The helpers read the fixture of the file running (`caseDir`, `$FAKE_PI_LOG`): call them only inside its tests
 * - `makeRepo`: a copy of a repo made once per process (`copyRepoTemplate`), so two repos share their first commit
 * - `makeCurrentRelease`: a release of the case's own factory home with the package's real code, for tests of which
 *   release a start runs from
 * - `fakePiEngine`: the Pi engine of the tests that run agents as engine threads; its service is stopped by the test
 *   (`hangingThread`: an agent's thread on it that worked and now writes nothing)
 * - A task at rest: `writeRestingTask` writes it without a process
 * - `caseTests`: a `test` whose body runs in a scope of its own, so an id built from `caseSerial()` stays the test's
 *   even when the body outlives its timeout and the next test has started
 */
import { factoryHome, releasesDir } from "../base/home.ts";
import { loadDefaults } from "../base/settings.ts";
import { ownFactoryRoot } from "../base/release-roots.ts";
import { AsyncLocalStorage } from "node:async_hooks";
import { createHash, randomBytes } from "node:crypto";
import { afterAll, afterEach, beforeEach, expect, test as bunTest } from "bun:test";
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, relative, resolve } from "node:path";
import type { HarnessId, ModelId } from "harness-bridge";
import type { MachineSettings } from "machine-settings";
import { callAction, FactoryError, type TaskView } from "../core.ts";
import { liveRunners, stopRunners } from "./launch.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { createPlanStore } from "../plan/plan-store.ts";
import type { AgentTable, FactoryTree, PlanState, State, StoredSettings, TaskAgents, WaveView } from "../answers.ts";
import { lastFactoryState } from "./session-inbox.ts";
import { handLockFile, lockFile, lockHeld } from "../base/lock.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import type { PiSlot } from "../pool/pi-slots.ts";
import { stopProcesses } from "../base/spawn.ts";
import { listTasks, writeTask, type TaskRecord } from "./tasks.ts";
import { stopWaveRunners, listWaves, planNameOf } from "../wave/wave-store.ts";
import { stopService } from "../../../harness-bridge/src/pi/client.ts";
import { busyUntilAborted, fakePiNativeCommand, fakePiPrompt, toolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { recordSessionThread, sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { transcriptItems } from "../agents/thread-transcript.ts";
import { connectEngine } from "../base/engine.ts";

// Without the preload (bunfig.toml), the factory home and memory-store root are the real ones and fixtures leak into them.
const memoryStoreRoot = process.env.MEMORY_STORE_ROOT;
if (memoryStoreRoot === undefined) throw new Error("MEMORY_STORE_ROOT is unset: run the tests from the repository root so the preload src/test-preload.ts (bunfig.toml) sets it");
const tempDir = resolve(tmpdir());
for (const [name, path] of [["factory home", factoryHome()], ["memory-store root", memoryStoreRoot]]) {
  if (relative(tempDir, resolve(path)).startsWith("..")) {
    throw new Error(`The ${name} ${path} is outside the temp dir: run the tests from the repository root so the preload src/test-preload.ts (bunfig.toml) sets them`);
  }
}

/** What the played agents and stand-in runners of this test noted of `kind` (`$FAKE_PI_LOG`), oldest first. */
export function noted<T = unknown>(kind: string): T[] {
  const log = process.env.FAKE_PI_LOG as string;
  if (!existsSync(log)) return [];
  return readFileSync(log, "utf8")
    .split("\n")
    .filter((line) => line.startsWith(`${kind} `))
    .map((line) => JSON.parse(line.slice(kind.length + 1)) as T);
}

/** The prompts the stand-in task runners got, oldest first. */
export const prompts = (): string[] => noted<string>("prompt");

const scope = new AsyncLocalStorage<number>();
let serial = 0;

/** The running test's serial, 1 and up; 0 outside a `caseTests` body. */
export const caseSerial = (): number => scope.getStore() ?? 0;

/** `n` as the last group of an id: 12 digits. */
export const caseDigits = (n = caseSerial()): string => String(n).padStart(12, "0");

/** A `test` whose body (after `setup`, when given) runs in a scope of its own. */
export function caseTests(setup?: () => void | Promise<void>): (name: string, body: () => unknown, timeoutMs?: number) => void {
  return (name, body, timeoutMs) =>
    bunTest(
      name,
      () =>
        scope.run(++serial, async () => {
          await setup?.();
          return body();
        }),
      timeoutMs,
    );
}

/** The git identity and config every fixture runs git with. */
export const GIT_ENV = {
  GIT_CONFIG_GLOBAL: "/dev/null",
  GIT_CONFIG_SYSTEM: "/dev/null",
  GIT_AUTHOR_NAME: "test",
  GIT_COMMITTER_NAME: "test",
  GIT_AUTHOR_EMAIL: "test@example.com",
  GIT_COMMITTER_EMAIL: "test@example.com",
};

export let scratch: string;
/** A PATH without any directory that holds `agent-worktree`. */
export let testPath: string;
export let caseDir: string;
let caseCount = 0;

/** Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo. */
export function assignAgentValues(values: Record<string, string>): () => void {
  const saved = process.env.FACTORY_PI_SLOT_ASSIGNMENT;
  const dir = mkdtempSync(join(tmpdir(), "factory-assignment-"));
  const file = join(dir, "assignment.json");
  const role = values.FACTORY_AGENT_ROLE ?? "coder";
  writeFileSync(file, JSON.stringify({ role, systemPrompt: "", values, startedAt: Date.now() }));
  process.env.FACTORY_PI_SLOT_ASSIGNMENT = file;
  return () => {
    if (saved === undefined) delete process.env.FACTORY_PI_SLOT_ASSIGNMENT;
    else process.env.FACTORY_PI_SLOT_ASSIGNMENT = saved;
    rmSync(dir, { recursive: true, force: true });
  };
}

/** As many pi-slots and reading folders as a test starts agents: a test runs the same on every machine. */
const TEST_FOLDERS = 64;

/** Points this process and what it starts to a machine file in `dir` that holds `settings`, with `TEST_FOLDERS` pi-slots unless they say otherwise. */
export function setMachine(settings: Partial<MachineSettings>, dir = caseDir): void {
  process.env.GIGACHAD_MACHINE_FILE = join(dir, "machine.yaml");
  writeFileSync(process.env.GIGACHAD_MACHINE_FILE, Bun.YAML.stringify({ agentSlots: TEST_FOLDERS, ...settings }));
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
    Object.assign(process.env, { PATH: testPath, HOME: scratch, PI_CODING_AGENT_DIR: join(caseDir, "agent"), MEMORY_STORE_ROOT: join(caseDir, "stores"), FAKE_PI_LOG: join(caseDir, "fake-pi.log"), FACTORY_READING_FOLDERS: String(TEST_FOLDERS), ...GIT_ENV });
    setMachine({});
    // Starting a task needs a factory models list; a test that wants none removes it.
    mkdirSync(join(caseDir, "agent", "factory"), { recursive: true });
    // With the models of defaults.yaml: a task without models of its own runs on them.
    writeFileSync(join(caseDir, "agent", "factory", "models.yaml"), Bun.YAML.stringify(["a/b", "c/d", ...Object.values(loadDefaults().models)]));
  });

  afterEach(async () => {
    // Wave runners first: they would start tasks while the tasks' runners stop.
    for (const wave of await listWaves({ scope: "all" })) await stopWaveRunners(wave.declaration.id);
    for (const record of await listTasks()) await stopRunners(record);
    restoreEnv(savedEnv);
  });

  afterAll(() => removeHome(scratch));
}

/** The factory's package inside a release, as in the monorepo. */
const RELEASE_PACKAGE_DIR = join("packages", "agent-factory");

/**
 * Makes the release `commit` (40 hex) in the case's factory home and points `current` at it; answers its factory root.
 * Its package is a copy, free to be broken by a test; the packages it depends on are the checkout's own.
 */
export function makeCurrentRelease(commit: string): string {
  const release = join(releasesDir(), commit);
  const root = join(release, RELEASE_PACKAGE_DIR);
  cpSync(ownFactoryRoot, root, { recursive: true, filter: (path) => !path.endsWith(".test.ts") });
  symlinkSync(resolve(ownFactoryRoot, "..", "..", "node_modules"), join(release, "node_modules"));
  const current = join(releasesDir(), "current");
  rmSync(current, { force: true });
  symlinkSync(join(commit, RELEASE_PACKAGE_DIR), current);
  return root;
}

/** Stops the tool server of the test's home, which outlives the runners that started it. */
export async function stopToolServer(): Promise<void> {
  const { lock } = toolServerPaths();
  // Read once: the server removes its lock as it ends, between two looks.
  const pid = Number((await readFile(lock, "utf8").catch(() => "")).split(" ")[0]);
  await stopProcesses(async () => ((await lockHeld(lock)) ? [pid] : []), "the tool server");
}

/** The state folder of the pi-slot or reading folder `slot`, beside its `slot.json`. */
export function folderStateDir(slot: PiSlot): string {
  const key = createHash("sha1").update(slot.id).digest("hex").slice(0, 12);
  const stateDirs = ["pi-slots", "reading-folders"].map((pool) => join(factoryHome(), pool, key));
  return stateDirs.find((dir) => existsSync(join(dir, "slot.json")))!;
}

/** A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir. */
export type FakePiEngine = {
  agentDir: string;
  stateDir: string;
  /** `<factoryHome>/agents.yaml` text whose `engine` key names this engine. */
  agentsYaml(): string;
  /** Stops the engine's service: it outlives the process that started it. */
  stop(): Promise<void>;
};

export function fakePiEngine(dir: string): FakePiEngine {
  const agentDir = join(dir, "pi-agent");
  const stateDir = join(dir, "pi-state");
  mkdirSync(agentDir, { recursive: true });
  return {
    agentDir,
    stateDir,
    agentsYaml: () => Bun.YAML.stringify({ engine: { agentDir, stateDir, piCommand: fakePiNativeCommand() } }),
    stop: () => stopService(stateDir),
  };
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

/** Stops every process whose command line holds `home` (a unique temporary directory), then removes it. */
export function removeHome(home: string): void {
  const prefix = `${home}/`;
  const holders = () =>
    readdirSync("/proc")
      .filter((name) => /^\d+$/.test(name) && Number(name) !== process.pid)
      .filter((name) => {
        try {
          return readFileSync(`/proc/${name}/cmdline`, "utf8").includes(prefix);
        } catch {
          return false;
        }
      })
      .map(Number);
  // A parent that dies may have started a child a moment before: kill until none is left.
  for (let round = 0; round < 50 && holders().length > 0; round++) {
    for (const pid of holders()) {
      try {
        process.kill(pid, round < 5 ? "SIGTERM" : "SIGKILL");
      } catch {}
    }
    Bun.sleepSync(20);
  }
  // Dependency checkouts (`dependency-checkouts.ts`) have no write bits: rm could not empty their folders.
  Bun.spawnSync(["chmod", "-R", "u+w", home]);
  rmSync(home, { recursive: true, force: true });
}

/** Sets the environment back to `saved`: a variable set since is removed. */
export function restoreEnv(saved: NodeJS.ProcessEnv): void {
  for (const key of Object.keys(process.env)) if (!(key in saved)) delete process.env[key];
  Object.assign(process.env, saved);
}

export function git(cwd: string, ...args: string[]): string {
  return execFileSync("git", args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
}

/** The template folders by the key of `copyRepoTemplate`: building a repo costs a process per git command. */
const repoTemplates = new Map<string, string>();

/**
 * Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,
 * so a key names the whole content; each repo is a copy of its own. `build` leaves no linked worktree and no absolute
 * path behind: the copy lies elsewhere.
 */
export function copyRepoTemplate(repo: string, key: string, build: (template: string) => void): void {
  let template = repoTemplates.get(key);
  if (template === undefined) {
    // In the run's folder, not the file's: one process may run several files, and this map outlives each one's scratch dir.
    template = mkdtempSync(join(tempDir, "repo-template-"));
    // Without git's template folder: its sample hooks are half the files of a new repo.
    git(template, "init", "--quiet", "--template=", "-b", "main");
    for (const dir of ["hooks", "info"]) mkdirSync(join(template, ".git", dir));
    build(template);
    repoTemplates.set(key, template);
  }
  cpSync(template, repo, { recursive: true });
  // The index holds the inodes of the template's files: a command that trusts it would take every file for changed.
  git(repo, "update-index", "-q", "--refresh");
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

/** Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory reads it. */
export function commitSettings(repo: string, settings: StoredSettings): void {
  const branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD");
  if (branch !== "main") throw new Error(`commitSettings: ${repo} must have main checked out, not ${branch}`);
  const path = join(repo, "factory.yaml");
  const config: unknown = existsSync(path) ? Bun.YAML.parse(readFileSync(path, "utf8")) : null;
  writeFileSync(path, Bun.YAML.stringify({ ...(config as object | null), settings }, null, 2));
  git(repo, "add", "factory.yaml");
  git(repo, "commit", "--quiet", "-m", "settings");
}

export async function until(check: () => boolean | Promise<boolean>, timeoutMs = 30_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!(await check())) {
    if (Date.now() > deadline) throw new Error("timed out waiting");
    await Bun.sleep(20);
  }
}

export const stateOf = async (record: TaskRecord) => (await lastFactoryState(record.sessionDir, record.sessionId))?.state;

/** A runner stand-in's script (`bun -e`): it ends at `$FAKE_RUNNER_END`, or once the test's home is gone. */
const RUNNER_STAND_IN = `import { existsSync } from "node:fs";
import { dirname } from "node:path";
while (!existsSync(process.env.FAKE_RUNNER_END) && existsSync(dirname(process.env.FAKE_RUNNER_END))) await Bun.sleep(20);
process.exit(0);`;

/**
 * Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:
 * `liveWaveRunners` or `liveRunners` finds it. It ends once `$FAKE_RUNNER_END` exists, sending nothing, or runs the
 * given `script` (`bun -e`) instead.
 */
export async function runnerHolding(lock: string, id: string, env: Record<string, string | undefined>, script = RUNNER_STAND_IN): Promise<Bun.Subprocess> {
  await lockFile(lock, "a runner holds it");
  const child = Bun.spawn(["bun", "-e", script, id], { env });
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

export async function startTask(repo: string, title = "feat: add b"): Promise<TaskRecord> {
  return recordOf((await callAction("tasks.start", { title, request: "add b.txt" }, { cwd: repo })) as TaskView);
}

/** The state entry of a written session: `gates` is why a started task is left `blocked`. */
export const stateEntry = (state: State) => ({ type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:01.000Z", data: { state, round: 1, reason: state === "blocked" ? "gates" : "start" } });

/**
 * Writes a task as an ended runner left it, no process started: its branch at `main`, its session in `state`
 * (`running`: its runner died). `fields` override `fakeRecord`'s. A real runner can take it up.
 */
export async function writeRestingTask(repo: string, state: State = "blocked", fields: Partial<TaskRecord> = {}): Promise<TaskRecord> {
  const record = { ...fakeRecord(fields.id ?? crypto.randomUUID(), repo), ...fields };
  git(repo, "branch", record.branch, "main");
  await writeTask(record);
  writeSession(record, [
    { type: "session", version: 3, id: record.sessionId, cwd: repo },
    { ...TASK_ENTRY, data: { ...TASK_ENTRY.data, branch: record.branch } },
    stateEntry(state),
  ]);
  return record;
}

/** The `FactoryError` `promise` rejects with. */
export async function failure(promise: Promise<unknown>): Promise<FactoryError> {
  const error = await promise.then(
    () => undefined,
    (caught: unknown) => caught,
  );
  if (!(error instanceof FactoryError)) throw new Error(`expected a FactoryError, got ${String(error)}`);
  return error;
}

export async function expectError(promise: Promise<unknown>, code: FactoryError["code"]): Promise<void> {
  expect((await failure(promise)).code).toBe(code);
}

/** Part of every fixed id and session id here: a concurrent test run (another worktree) never matches these runners. */
export const RUN = randomBytes(2).toString("hex");
export const ID_1 = `abc10000-${RUN}-4000-8000-000000000001`;
export const ID_2 = `abc20000-${RUN}-4000-8000-000000000002`;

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
    start: `/factory start ${JSON.stringify({ request: "r", title: `feat: task ${id.slice(0, 8)}`, settings: TASK_ENTRY.data.settings, agents: TASK_AGENTS })}`,
  };
}

/** A session's first entry, as the plugin writes it: a state needs a task. */
/** The launches of a test task's agents. */
export const TASK_AGENTS: TaskAgents = { coder: { tier: "big", model: "test/coder", thinking: null } };

export const TASK_ENTRY = { type: "custom", customType: "factory-task", timestamp: "2026-01-01T00:00:00.000Z", data: { mainBranch: "main", settings: { branch: "main", maxRounds: 2 }, agents: TASK_AGENTS } };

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

export async function registeredRepo(withConfig = true): Promise<string> {
  const repo = makeRepo(withConfig);
  await callAction("repos.add", {}, { cwd: repo });
  return repo;
}

export async function startWave(repo: string, tasks: unknown, extra: Record<string, unknown> = {}): Promise<WaveView> {
  const params = { tag: TAG, title: "feat: Wave one", request: "review the wave", tasks, ...extra };
  return ((await callAction("waves.start", params, { cwd: repo, origin: "session-0" })) as { wave: WaveView }).wave;
}

export const getWave = async (id: string) => ((await callAction("waves.get", { id })) as { wave: WaveView }).wave;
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

/** The fake orchestrator's marker file: each turn holds until it exists (`FAKE_REVIEW_GATE`). */
export const reviewGate = () => join(caseDir, "orchestrator-gate");

export type Listing = { waves: WaveView[]; plans: { plan: string }[]; tree: FactoryTree; agents: AgentTable };

/** A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record. */
export async function startPlanStore(repo: string): Promise<PlanState> {
  return createPlanStore(repo, `plan-${crypto.randomUUID()}`, repo, undefined);
}

/** The fields of a seeded specification record; the record's defaults for the others (`repo` "": the brainstorm's own). */
export type SeededSpecification = { title: string; repo?: string; today?: string[]; requirements?: string[]; constraints?: string[]; from?: string[] };

/**
 * A plan store of `repo` with its plan record and `specifications` in `repo`'s brainstorm, as the approval leaves them;
 * `specificationIds` in the order given. Without specifications the record is unapproved: the approval refuses an
 * approved plan without any, and a final wave runs the approval (`landFinishedPlan`), which would note that refusal.
 */
export async function approvedPlanStore(repo: string, specifications: SeededSpecification[] = []): Promise<{ plan: PlanState; planId: string; specificationIds: string[] }> {
  const plan = await startPlanStore(repo);
  const brainstorm = await openBrainstorm(repo);
  const planName = planNameOf(plan.plan);
  const approved = specifications.length > 0 ? "yes" : "no";
  const record = await brainstorm.logs.plan.add({ plan_name: planName, approved }, "user");
  const specificationIds: string[] = [];
  for (const specification of specifications) specificationIds.push((await brainstorm.logs.specification.add({ plan_name: planName, ...specification }, "user")).id);
  return { plan, planId: record.id, specificationIds };
}
