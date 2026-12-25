/**
 * Runs the same small plan with agents as Pi processes and as engine threads, with real models, and compares the two
 * from the factory's own records.
 *
 *   bun scripts/compare-ways.ts run [--way pi|thread] [--root <dir>] [--setup-only]
 *   bun scripts/compare-ways.ts probe --root <dir>    one directed thread coder: refused ask, stop between steps
 *   bun scripts/compare-ways.ts report <root>...      the comparison again, from the records of earlier runs
 *   bun scripts/compare-ways.ts clean <root>          removes clones, slots and links, keeps the records
 *
 * - A run costs money (about 4 to 5 USD per way) and takes long: start it detached (`setsid nohup ... &`)
 * - Each way has a root of its own, `<root>/<way>`: Pi agent dir with factory home, engine state, memory stores, a
 *   `factory` command of this checkout and a clone without a remote at `BASE_COMMIT`. The owner's agent dir is only read;
 *   logins are linked, never copied. A trial process gets `trialEnv`, nothing of the caller's factory session
 * - Both homes name the trial's engine service: without the `engine` key the tool server would connect to the owner's
 * - Processes are the trial's when their `PI_CODING_AGENT_DIR` lies below the root; only those are ended
 * - Do not edit the factory or harness-bridge while a run goes on: the run's processes run from this checkout
 */
import { chmodSync, cpSync, existsSync, mkdirSync, readdirSync, readFileSync, readlinkSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { readdir, readFile, readlink } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import type { AgentWay } from "../src/answers.ts";

/** The commit before the first of the trial's changes landed. */
const BASE_COMMIT = "e5b8cd7e3";
/** Landed the first specification with this test, which judges its result. */
const LANDED_COMMIT = "185ff086e";
const LANDED_TEST = "packages/agent-factory/src/pool/pi-slots-folder.test.ts";
const PLAN_NAME = "compare";

const SPECIFICATIONS = [
  {
    title: "fix(factory): wait for a busy git lock when a slot is prepared",
    today: ["Preparing a reused pi-slot folder (packages/agent-factory/src/pool/pi-slots-folder.ts) fails at once when another process holds the folder's git `index.lock`."],
    requirements: [
      "Preparing a reused folder waits a few seconds while git refuses because of an existing index.lock, then fails with git's own message",
      "The index.lock is never deleted: its owner may be alive",
      "Another git error is not tried again",
      "Tests show each of these",
    ],
    constraints: ["Only packages/agent-factory/src/pool changes"],
  },
  {
    title: "docs: idle live previews stop",
    today: [".docs/agent-factory.md says which live previews run, but not what happens to one nobody looks at."],
    requirements: [
      "The document says that a live preview not selected for a while stops, how long that is, how often it is checked, what keeps it running and how the browser selects it again, as the code does it",
    ],
    constraints: ["Documentation only: change no code"],
  },
];
/** Only when no orchestrator gave a task to a documenter. */
const DOCUMENTER_TASK = {
  title: "docs: name the files of the pi-slot pool",
  request: "In packages/agent-factory/README.md, add one line that says which source files under src/pool/ prepare pi-slot folders and host their agents. Documentation only.",
  role: "documenter",
};
const SCOUT_CONCERN = "How is a reused pi-slot folder reset before an agent gets it, and which of its git commands fail while another process holds index.lock?";
const PROBE_TASK = {
  title: "docs: add a probe note",
  request: [
    "Follow these steps exactly; they test the factory, not the repository.",
    "1. In ONE message, make two tool calls: read README.md, and factory_ask_supervisor with the question \"Which word goes into probe.md?\".",
    "2. The ask will be refused. Then call factory_ask_supervisor alone, with the same question.",
    "3. After the answer, write probe.md holding exactly that word, and end.",
  ].join("\n"),
};
const SUPERVISOR_ANSWER = "Decide it yourself: take the simplest option that meets the specification, and go on.";

const WAY_TIMEOUT_MS = 100 * 60_000;
const POLL_MS = 15_000;
const SAMPLE_MS = 1_000;
/** A wave that still needs the supervisor after this many answers has failed. */
const MAX_ANSWERS = 3;
/** How long after an ask the probe waits for a model request that must not come. */
const QUIET_AFTER_ASK_MS = 30_000;
const CLOCK_TICKS_PER_SECOND = 100;

const PACKAGE_ROOT = resolve(import.meta.dirname, "..");
const CHECKOUT = resolve(PACKAGE_ROOT, "..", "..");
const OWNER_AGENT_DIR = join(homedir(), ".pi", "agent");
/** Only read through a link: the logins, the model catalogue and the installed extensions. */
const LINKED_AGENT_ENTRIES = ["auth.json", "models.json", "models-store.json", "npm", "git", "bin"];
const COPIED_AGENT_ENTRIES = ["context-prune", "extensions/pi-rtk-optimizer", "hashline.json"];
const INHERITED_ENV = ["HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "SHELL", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "PI_AGENT_BROWSER_BIN"];
const GATE = "cd packages/agent-factory && bun run types && bun test src/pool/pi-slots-folder.test.ts";
/** A worktree the factory adds itself has no packages: the clone's are copied. */
const COPY_PACKAGES = 'set -e; main=$(git worktree list --porcelain | sed -n "1s/^worktree //p"); [ -d node_modules ] || cp -a --reflink=auto "$main/node_modules" node_modules';

const WAYS: AgentWay[] = ["pi", "thread"];
const PROCESS_KINDS = {
  "tool server": "tool-server-runner.ts",
  "engine service": "harness-bridge/src/pi/service/main",
  "task runners": "src/task/runner.ts",
  "wave runners": "src/wave/wave-runner.ts",
  "pi-slot hosts": "src/pool/pi-slot-host-runner.ts",
};
type ProcessKind = keyof typeof PROCESS_KINDS;

type Trial = { way: AgentWay; dir: string; agentDir: string; home: string; engineDir: string; repo: string; env: Record<string, string> };
type Launch = {
  role: string;
  session: string;
  isFirst: boolean;
  model: string | null;
  launchedAtMs: number;
  firstRequestMs: number | null;
  wallMs: number | null;
  cpuMs: number | null;
  memoryPeakBytes: number | null;
  processesPeak: number | null;
  startedHost: boolean;
};
type Session = { role: string; agent: string; session: string; succeeded: boolean | null; costUsd: number; modelMs: number | null; toolsMs: number | null; entries: number };
type Outcome = { isLanded: boolean; elapsedMs: number; failure: string | null; landedTest: string };
type Sampled = { cpuMs: Partial<Record<ProcessKind, number>>; hostStarts: number[] };
type Records = Outcome & Sampled & { way: AgentWay; launches: Launch[]; sessions: Session[]; providerEvents: string[]; toolFailures: string[] };

const log = (line: string) => console.log(`${new Date().toISOString()} ${line}`);

function command(argv: string[], cwd: string, env: Record<string, string | undefined> = process.env): string {
  const result = Bun.spawnSync(argv, { cwd, env, stdout: "pipe", stderr: "pipe" });
  if (result.exitCode !== 0) throw new Error(`${argv.join(" ")} in ${cwd} exited ${result.exitCode}: ${result.stdout}${result.stderr}`);
  return result.stdout.toString();
}

// The trial's own world

function trialAt(root: string, way: AgentWay, name: string = way): Trial {
  const dir = join(root, name);
  const agentDir = join(dir, "agent");
  const env = Object.fromEntries(INHERITED_ENV.flatMap((key) => (process.env[key] === undefined ? [] : [[key, process.env[key]]])));
  // Without `~/.local/bin`: its `agent-worktree` puts worktrees into the owner's folder, its `factory` is the owner's.
  const hostPath = (process.env.PATH ?? "").split(":").filter((path) => path !== join(homedir(), ".local", "bin") && !path.includes("node_modules"));
  return {
    way,
    dir,
    agentDir,
    home: join(agentDir, "factory"),
    engineDir: join(dir, "engine"),
    repo: join(dir, "gigachad-bot"),
    env: {
      ...env,
      PATH: [join(dir, "bin"), ...hostPath].join(":"),
      PI_CODING_AGENT_DIR: agentDir,
      MEMORY_STORE_ROOT: join(dir, "stores"),
      PI_SESSION_ID: `compare-ways-supervisor-${way}`,
    },
  };
}

function writeShim(path: string, entry: string): void {
  writeFileSync(path, `#!/bin/sh\nexec "${process.execPath}" "${entry}" "$@"\n`);
  chmodSync(path, 0o755);
}

function prepareAgentDir(trial: Trial): void {
  mkdirSync(trial.home, { recursive: true });
  for (const entry of LINKED_AGENT_ENTRIES) if (existsSync(join(OWNER_AGENT_DIR, entry))) symlinkSync(join(OWNER_AGENT_DIR, entry), join(trial.agentDir, entry));
  for (const entry of COPIED_AGENT_ENTRIES) if (existsSync(join(OWNER_AGENT_DIR, entry))) cpSync(join(OWNER_AGENT_DIR, entry), join(trial.agentDir, entry), { recursive: true });
  const settings = JSON.parse(readFileSync(join(OWNER_AGENT_DIR, "settings.json"), "utf8"));
  // The owner's factory plugin lies beside their factory home, which the trial has none of.
  const packages = (settings.packages ?? []).filter((source: unknown) => typeof source !== "string" || !source.startsWith("factory/"));
  writeFileSync(join(trial.agentDir, "settings.json"), JSON.stringify({ ...settings, packages }, null, 2));

  const ownerHome = join(OWNER_AGENT_DIR, "factory");
  const ownerAgents = join(ownerHome, "agents.yaml");
  const agents = existsSync(ownerAgents) ? (Bun.YAML.parse(readFileSync(ownerAgents, "utf8")) as object) : {};
  const engine = { agents: trial.way === "thread", agentDir: trial.agentDir, stateDir: trial.engineDir };
  writeFileSync(join(trial.home, "agents.yaml"), Bun.YAML.stringify({ ...agents, engine }, null, 2));
  if (existsSync(join(ownerHome, "models.yaml"))) cpSync(join(ownerHome, "models.yaml"), join(trial.home, "models.yaml"));
}

function prepareClone(trial: Trial): void {
  const gitDir = command(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], CHECKOUT).trim();
  const git = (...args: string[]) => command(["git", ...args], trial.repo, trial.env);
  mkdirSync(trial.repo, { recursive: true });
  git("init", "--quiet", "-b", "main");
  // Only the base and its ancestors: no agent can read how the changes landed.
  git("fetch", "--quiet", gitDir, command(["git", "rev-parse", BASE_COMMIT], CHECKOUT).trim());
  git("reset", "--quiet", "--hard", "FETCH_HEAD");
  const { settings } = Bun.YAML.parse(readFileSync(join(CHECKOUT, "factory.yaml"), "utf8")) as { settings: object };
  const factoryYaml = {
    settings,
    render_map: false,
    hooks: { after_create: [["bash", "-c", COPY_PACKAGES]] },
    gates: [["bash", "-c", GATE]],
  };
  writeFileSync(join(trial.repo, "factory.yaml"), Bun.YAML.stringify(factoryYaml, null, 2));
  git("commit", "--quiet", "-m", "chore: the trial's own factory.yaml", "factory.yaml");
  command(["bun", "install", "--frozen-lockfile", "--ignore-scripts"], trial.repo, trial.env);
  command(["bash", "-c", GATE], trial.repo, trial.env);
}

function prepare(trial: Trial): void {
  if (existsSync(trial.dir)) throw new Error(`${trial.dir} exists: give a new --root or clean it first`);
  const bin = join(trial.dir, "bin");
  mkdirSync(bin, { recursive: true });
  mkdirSync(join(trial.dir, "stores"));
  writeShim(join(bin, "factory"), join(PACKAGE_ROOT, "src", "cli.ts"));
  writeShim(join(bin, "memory-store"), join(CHECKOUT, "packages", "memory-store", "ts", "cli", "main.ts"));
  // Without it a pi-slot folder gets no packages.
  const agentSubvol = Bun.which("agent-subvol");
  if (agentSubvol !== null) symlinkSync(agentSubvol, join(bin, "agent-subvol"));
  prepareAgentDir(trial);
  prepareClone(trial);
}

/** One factory action of the trial's supervisor, on the trial's own command. */
async function factory<Result = any>(trial: Trial, action: string, params: object = {}): Promise<Result> {
  const child = Bun.spawn([join(trial.dir, "bin", "factory"), action, JSON.stringify(params), "--call"], { cwd: trial.repo, env: trial.env, stdout: "pipe", stderr: "pipe" });
  const [stdout, stderr] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text()]);
  await child.exited;
  if (stdout.trim() === "") throw new Error(`factory ${action} answered nothing: ${stderr}`);
  const { result, error } = JSON.parse(stdout.trim().split("\n").at(-1)!);
  if (error !== undefined) throw new Error(`factory ${action}: ${error.code}: ${error.message}`);
  return result;
}

/** A subcommand of this script run as a trial process: it reads the trial's records through the factory's modules. */
function asTrialProcess<Answer>(trial: Trial, ...args: string[]): Answer {
  return JSON.parse(command([process.execPath, import.meta.path, ...args], trial.repo, trial.env).trim().split("\n").at(-1)!);
}

// The trial's processes

type Process = { pid: number; cmdline: string; cwd: string; agentDir: string };

async function processes(): Promise<Process[]> {
  const pids = (await readdir("/proc")).filter((name) => /^\d+$/.test(name)).map(Number);
  const read = async (pid: number): Promise<Process | null> => {
    try {
      const [environ, cmdline, cwd] = await Promise.all([readFile(`/proc/${pid}/environ`, "utf8"), readFile(`/proc/${pid}/cmdline`, "utf8"), readlink(`/proc/${pid}/cwd`)]);
      const agentDir = environ.split("\0").find((entry) => entry.startsWith("PI_CODING_AGENT_DIR="));
      return { pid, cmdline: cmdline.replaceAll("\0", " "), cwd, agentDir: agentDir?.slice("PI_CODING_AGENT_DIR=".length) ?? "" };
    } catch {
      // ended meanwhile, or another user's
      return null;
    }
  };
  const all = await Promise.all(pids.filter((pid) => pid !== process.pid).map(read));
  return all.filter((found) => found !== null);
}

const isOf = (root: string) => (found: Process) => found.agentDir.startsWith(`${root}/`);

/** CPU time and start of a process; `waited`: with that of the children it waited for. Null once it ended. */
async function processStat(pid: number, waited: boolean): Promise<{ cpuMs: number; startedAt: number } | null> {
  const stat = await readFile(`/proc/${pid}/stat`, "utf8").catch(() => null);
  if (stat === null) return null;
  // The fields after the parenthesised command name, from field 3 (state) on.
  const fields = stat.slice(stat.lastIndexOf(")") + 2).split(" ").map(Number);
  const [user, system, childUser, childSystem] = fields.slice(11, 15);
  const bootedAt = Number(readFileSync("/proc/stat", "utf8").match(/^btime (\d+)/m)![1]) * 1000;
  const toMs = 1000 / CLOCK_TICKS_PER_SECOND;
  const ticks = user + system + (waited ? childUser + childSystem : 0);
  return { cpuMs: ticks * toMs, startedAt: bootedAt + fields[19] * toMs };
}

/** Samples what the trial's own processes use, which no agent's reading holds, and when pi-slot hosts start. */
function sampleProcesses(trial: Trial): { end(): Promise<Sampled> } {
  const seen = new Map<number, { kind: ProcessKind; cpuMs: number; startedAt: number }>();
  let isEnding = false;
  const sample = async () => {
    for (const found of (await processes()).filter(isOf(trial.dir))) {
      const kind = (Object.keys(PROCESS_KINDS) as ProcessKind[]).find((name) => found.cmdline.includes(PROCESS_KINDS[name]));
      if (kind === undefined) continue;
      // The tool server runs each served call as its child, so those count for it.
      const stat = await processStat(found.pid, kind === "tool server");
      if (stat !== null) seen.set(found.pid, { kind, ...stat });
    }
  };
  const loop = (async () => {
    while (!isEnding) {
      await sample();
      await sleep(SAMPLE_MS);
    }
  })();
  return {
    async end() {
      isEnding = true;
      await loop;
      const cpuMs: Sampled["cpuMs"] = {};
      for (const { kind, cpuMs: used } of seen.values()) cpuMs[kind] = (cpuMs[kind] ?? 0) + used;
      return { cpuMs, hostStarts: [...seen.values()].filter(({ kind }) => kind === "pi-slot hosts").map(({ startedAt }) => startedAt) };
    },
  };
}

/** Ends the processes of the trial below `dir` and reports others that still name it. */
async function endProcesses(dir: string): Promise<void> {
  for (const signal of ["SIGTERM", "SIGKILL"] as const) {
    for (const { pid } of (await processes()).filter(isOf(dir))) {
      try {
        process.kill(pid, signal);
      } catch {
        // ended meanwhile
      }
    }
    await sleep(5_000);
  }
  const left = (await processes()).filter((found) => found.cwd.startsWith(dir) || found.cmdline.includes(`${dir}/`));
  for (const { pid, cmdline } of left) log(`still running and naming ${dir}, not ended: ${pid} ${cmdline.slice(0, 200)}`);
  log(`${(await processes()).filter(isOf(dir)).length} processes of ${dir} are left`);
}

// The work

type Waiting = { id: string; action: "tasks.message" | "waves.message"; why: string };

/** Answers each asker once per reason; fails when one keeps asking. */
function supervisor(trial: Trial) {
  const answers = new Map<string, number>();
  const answered = new Set<string>();
  return async (waiting: Waiting[]) => {
    for (const { id, action, why } of waiting) {
      if (answered.has(`${id} ${why}`)) continue;
      const count = (answers.get(id) ?? 0) + 1;
      if (count > MAX_ANSWERS) throw new Error(`${id} still needs the supervisor after ${MAX_ANSWERS} answers: ${why}`);
      answers.set(id, count);
      answered.add(`${id} ${why}`);
      log(`${trial.way}: answering ${id} (${why})`);
      await factory(trial, action, { id, text: SUPERVISOR_ANSWER }).catch((error) => log(String(error)));
    }
  };
}

async function until<Value>(what: string, deadline: number, look: () => Promise<Value | null>): Promise<Value> {
  while (Date.now() < deadline) {
    const value = await look();
    if (value !== null) return value;
    await sleep(POLL_MS);
  }
  throw new Error(`timed out waiting for ${what}`);
}

async function approvePlan(trial: Trial): Promise<void> {
  // The architect and the plan's waves start only in a registered repository.
  await factory(trial, "repos.add", { repo: trial.repo });
  await factory(trial, "brainstorm.open");
  const call = (record: string, op: string, more: object) => factory(trial, "brainstorm.call", { record, op, ...more });
  const plan = await call("plan", "add", { data: { plan_name: PLAN_NAME, architect: "yes", approved: "no" } });
  for (const specification of SPECIFICATIONS) await call("specification", "add", { data: { plan_name: PLAN_NAME, ...specification } });
  await call("plan", "edit", { id: plan.item.id, based_on_seq: plan.item.seq, data: { approved: "yes" } });
}

/** Waits until every wave of the plan merged, then lands the plan. */
async function landPlan(trial: Trial, deadline: number): Promise<void> {
  const plan = `${basename(trial.repo)}/${PLAN_NAME}`;
  const answer = supervisor(trial);
  let isFinishing = false;
  let lastSeen = "";
  await until("the plan to land", deadline, async () => {
    const brainstorm = await factory(trial, "brainstorm.get");
    const failedTurn = JSON.stringify(brainstorm.graph).match(/"kind":"agent"[^}]*"state":"(failed|interrupted)"/);
    const { waves } = await factory(trial, "waves.list", { all: true });
    const state = await factory(trial, "plans.get", { plan }).catch(() => null);
    const seen = `${state?.stage ?? "no plan store"} ${waves.map((wave: any) => `${wave.tag}=${wave.stage} ${wave.counts.done}/${wave.counts.total}`).join(" ")}${failedTurn ? ` agent ${failedTurn[1]}` : ""}`;
    if (seen !== lastSeen) log(`${trial.way}: ${seen}`);
    lastSeen = seen;
    if (state?.stage === "landed") return true;
    await answer(waves.filter((wave: any) => wave.attention).map((wave: any) => ({ id: wave.id, action: "waves.message", why: `${wave.stage} ${wave.reason}` })));
    const isEveryWaveMerged = state !== null && waves.length >= SPECIFICATIONS.length && waves.every((wave: any) => ["merged", "cancelled"].includes(wave.stage));
    if (isEveryWaveMerged && !isFinishing) {
      isFinishing = true;
      log(`${trial.way}: plans.finish ${JSON.stringify(await factory(trial, "plans.finish", { plan }))}`);
    }
    return null;
  });
}

/** Waits until the lone task is done, answering what it asks. */
async function finishTask(trial: Trial, id: string, deadline: number): Promise<void> {
  const answer = supervisor(trial);
  await until(`task ${id}`, deadline, async () => {
    const task = await factory(trial, "tasks.get", { id });
    if (task.state === "done") return true;
    if (task.state === "blocked" || task.state === "cancelled") throw new Error(`task ${id} is ${task.state}`);
    if (task.state === "waiting_answer") await answer([{ id, action: "tasks.message", why: "a question" }]);
    return null;
  });
}

/** Does the trial's result pass the test that landed with the first specification? */
function judgeByLandedTest(trial: Trial): string {
  const test = join(trial.repo, LANDED_TEST);
  const own = readFileSync(test, "utf8");
  writeFileSync(test, command(["git", "show", `${LANDED_COMMIT}:${LANDED_TEST}`], CHECKOUT));
  const result = Bun.spawnSync(["bun", "test", LANDED_TEST.replace("packages/agent-factory/", "")], { cwd: join(trial.repo, "packages", "agent-factory"), env: trial.env });
  writeFileSync(test, own);
  const output = result.stderr.toString().trim().split("\n");
  const failed = output.filter((line) => line.startsWith("(fail)"));
  return result.exitCode === 0 ? "passed" : `failed: ${[...failed, ...output.slice(-4)].join(" | ")}`;
}

async function runWay(root: string, way: AgentWay, isSetupOnly: boolean): Promise<void> {
  const trial = trialAt(root, way);
  log(`${way}: preparing ${trial.dir}`);
  prepare(trial);
  if (isSetupOnly) return;
  const startedAt = Date.now();
  const deadline = startedAt + WAY_TIMEOUT_MS;
  const sampler = sampleProcesses(trial);
  let failure: string | null = null;
  try {
    const scout = await factory(trial, "scouts.start", { concern: SCOUT_CONCERN, wait: true });
    log(`${way}: scout ${scout.scout.state}`);
    await approvePlan(trial);
    await landPlan(trial, deadline);
    const roles = asTrialProcess<string[]>(trial, "roles");
    if (!roles.includes("documenter")) {
      const task = await factory(trial, "tasks.start", DOCUMENTER_TASK);
      await finishTask(trial, task.id, deadline);
    }
  } catch (error) {
    failure = String(error);
    log(`${way}: ${failure}`);
  }
  const outcome: Outcome = { isLanded: failure === null, elapsedMs: Date.now() - startedAt, failure, landedTest: judgeByLandedTest(trial) };
  try {
    // The sampler ends first: collecting reads the transcripts through the engine, which is no cost of the run.
    const sampled = await sampler.end();
    const records: Records = { way, ...outcome, ...sampled, ...asTrialProcess<Pick<Records, "launches" | "sessions" | "providerEvents" | "toolFailures">>(trial, "collect", trial.home) };
    for (const launch of records.launches) launch.startedHost = isHostStart(launch, records.hostStarts);
    writeFileSync(join(root, `${way}.json`), JSON.stringify(records, null, 2));
    log(`${way}: cost ${records.sessions.reduce((sum, session) => sum + session.costUsd, 0).toFixed(2)} USD`);
  } finally {
    await endProcesses(trial.dir);
  }
}

/** A host that started between the launch and its first request was started by it. */
function isHostStart({ launchedAtMs, firstRequestMs }: Launch, hostStarts: number[]): boolean {
  if (firstRequestMs === null) return false;
  // `/proc` start times are whole clock ticks after a boot time given in whole seconds.
  return hostStarts.some((start) => start >= launchedAtMs - 1000 && start <= launchedAtMs + firstRequestMs);
}

// Reading a trial's records (run as a trial process)

async function agentRecords(home: string): Promise<{ handle: string; session: { dir: string; id: string } }[]> {
  const { readJsonl } = await import("../src/base/util.ts");
  const dir = join(home, "agents");
  const files = existsSync(dir) ? readdirSync(dir).filter((name) => name.endsWith(".jsonl")) : [];
  return (await Promise.all(files.map((name) => readJsonl<{ handle: string; session: { dir: string; id: string } }>(join(dir, name))))).flat();
}

async function collect(home: string): Promise<Pick<Records, "launches" | "sessions" | "providerEvents" | "toolFailures">> {
  const { readRunFacts } = await import("../src/base/run-facts.ts");
  const { agentSessionEntries } = await import("../src/agents/thread-transcript.ts");
  const { sessionUsage } = await import("../src/agents/metrics.ts");
  const { sessionTime } = await import("../src/agents/session-figures.ts");
  const { callAction } = await import("../src/core.ts");
  const context = { cwd: process.cwd(), origin: process.env.PI_SESSION_ID };
  const act = (action: string, params: object = {}) => callAction(action as any, params as any, context) as Promise<any>;

  const facts = await readRunFacts("all");
  const tasks = (await act("tasks.list", { all: true })).tasks;
  const waves = (await act("waves.list", { all: true })).waves;
  const { graph } = await act("brainstorm.get");

  const succeeded = async (role: string, agent: string, wave: string | null): Promise<boolean | null> => {
    const id = agent.slice(agent.indexOf(":") + 1);
    if (role === "coder" || role === "documenter") return tasks.find((task: any) => task.id === id)?.state === "done";
    if (role === "reviewer" || role === "orchestrator") return waves.find((row: any) => row.id === wave)?.stage === "merged";
    if (role === "scout") return (await act("scouts.get", { id })).scout.state === "done";
    if (role === "architect") return !graph.nodes.some((node: any) => node.agent?.role === "architect" && node.state !== "done");
    return null;
  };

  const inOrder = facts.launches.toSorted((a, b) => a.at.localeCompare(b.at));
  const launches = inOrder.map((launch, index) => {
    const next = inOrder.slice(index + 1).find((later) => later.session === launch.session);
    const readings = facts.agentReadings.filter((reading) => reading.session === launch.session && reading.at >= launch.at && (next === undefined || reading.at < next.at));
    const last = readings.at(-1);
    const usage = last?.usage;
    const hasCpu = usage?.cpuUserMs != null && usage.cpuSystemMs != null;
    return {
      role: launch.role,
      session: launch.session,
      isFirst: inOrder.findIndex((earlier) => earlier.session === launch.session) === index,
      model: launch.model,
      launchedAtMs: Date.parse(launch.at),
      firstRequestMs: last?.firstRequestMs ?? null,
      wallMs: last === undefined ? null : Date.parse(last.at) - Date.parse(launch.at),
      cpuMs: hasCpu ? usage.cpuUserMs! + usage.cpuSystemMs! : null,
      memoryPeakBytes: usage?.memoryPeakBytes ?? null,
      processesPeak: usage?.pidsPeak ?? null,
      startedHost: false,
    };
  });

  const records = await agentRecords(home);
  const sessions: Session[] = [];
  for (const launch of inOrder.filter((found, index) => inOrder.findIndex((earlier) => earlier.session === found.session) === index)) {
    const record = records.find((found) => found.session.id === launch.session);
    if (record === undefined) throw new Error(`no agent record of session ${launch.session} (${launch.agent})`);
    const entries = await agentSessionEntries(record.session);
    sessions.push({
      role: launch.role,
      agent: launch.agent,
      session: launch.session,
      succeeded: await succeeded(launch.role, launch.agent, launch.wave),
      costUsd: sessionUsage(entries).cost,
      ...sessionTime(entries),
      entries: entries.length,
    });
  }
  const failuresLog = join(home, "tool-failures.jsonl");
  return {
    launches,
    sessions,
    providerEvents: facts.providerEvents.map((event) => `${event.role} ${event.kind}: ${event.message.slice(0, 200)}`),
    toolFailures: existsSync(failuresLog) ? readFileSync(failuresLog, "utf8").trim().split("\n") : [],
  };
}

// The probe

/** What the probe's thread did: its requests and the results of its asks. */
async function inspectTask(home: string, taskId: string): Promise<{ requests: number; asks: string[]; threads: number }> {
  const { agentSessionEntries } = await import("../src/agents/thread-transcript.ts");
  const { sessionThreads } = await import("../src/agents/agent-runs.ts");
  const { modelCall } = await import("../src/agents/metrics.ts");
  const record = (await agentRecords(home)).find((found) => found.handle === `coder:${taskId}`);
  if (record === undefined) throw new Error(`no agent record of task ${taskId}`);
  const entries = await agentSessionEntries(record.session);
  const messages = entries.map((entry) => entry.message as { role?: string; toolName?: string; isError?: boolean; content?: { text?: string }[] } | undefined);
  const asks = messages
    .filter((message) => message?.role === "toolResult" && message.toolName === "factory_ask_supervisor")
    .map((message) => `${message!.isError ? "refused" : "taken"}: ${message!.content?.map((part) => part.text).join(" ").slice(0, 200)}`);
  return { requests: entries.filter((entry) => modelCall(entry) !== null).length, asks, threads: (await sessionThreads(record.session)).length };
}

/** Where the `factory` links of the threads' agent dirs point. */
function factoryLinks(engineDir: string): string[] {
  const launches = join(engineDir, "launch");
  const links = readdirSync(launches).map((thread) => join(launches, thread, "agent", "factory"));
  return [...new Set(links.filter((link) => existsSync(link)).map((link) => readlinkSync(link)))];
}

async function probe(root: string): Promise<void> {
  const trial = trialAt(root, "thread", "probe");
  prepare(trial);
  const deadline = Date.now() + WAY_TIMEOUT_MS;
  try {
    const { id } = await factory(trial, "tasks.start", PROBE_TASK);
    await until("the probe's question", deadline, async () => ((await factory(trial, "tasks.get", { id })).state === "waiting_answer" ? true : null));
    log(`probe: factory links of the threads: ${factoryLinks(trial.engineDir).join(", ")} (expected ${trial.home})`);
    const inspect = () => asTrialProcess<Awaited<ReturnType<typeof inspectTask>>>(trial, "inspect", trial.home, id);
    const atAsk = inspect();
    await sleep(QUIET_AFTER_ASK_MS);
    log(`probe: asks ${JSON.stringify(atAsk.asks)}; model requests at the ask ${atAsk.requests}, ${QUIET_AFTER_ASK_MS / 1000} s later ${inspect().requests}`);
    await factory(trial, "tasks.message", { id, text: "kingfisher" });
    // Until the task takes the answer it still reads as waiting, which `finishTask` would answer again.
    await sleep(POLL_MS);
    await finishTask(trial, id, deadline);
    const end = inspect();
    log(`probe: done with ${end.requests} model requests in ${end.threads} thread(s); probe.md: ${readFileSync(join(trial.repo, "probe.md"), "utf8").trim()}`);
  } finally {
    await endProcesses(trial.dir);
  }
}

// The comparison

const known = (values: (number | null)[]): number[] => values.filter((value) => value !== null);
const median = (values: number[]) => values.toSorted((a, b) => a - b)[Math.floor((values.length - 1) / 2)];
const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);

/** `format` of `combine` over the known values, "unknown" without any; `(n unknown)` when some are missing. */
function figure(values: (number | null)[], combine: (values: number[]) => number, format: (value: number) => string): string {
  const present = known(values);
  if (present.length === 0) return "unknown";
  const missing = values.length - present.length;
  return `${format(combine(present))}${missing === 0 ? "" : ` (${missing} unknown)`}`;
}

const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;
const megabytes = (bytes: number) => `${Math.round(bytes / 2 ** 20)} MB`;

function roleRow(role: string, records: Records): string | null {
  const sessions = records.sessions.filter((session) => session.role === role);
  if (sessions.length === 0) return null;
  const launches = records.launches.filter((launch) => launch.role === role);
  const first = launches.filter((launch) => launch.isFirst);
  const startKind = records.way === "pi" ? `, ${first.filter((launch) => launch.startedHost).length}/${first.length} started a host` : "";
  const cells = [
    role,
    records.way,
    `${sessions.filter((session) => session.succeeded === true).length}/${sessions.length}`,
    `${figure(first.map((launch) => launch.firstRequestMs), median, seconds)}${startKind}`,
    `${figure(sessions.map((session) => session.modelMs), sum, seconds)} + ${figure(sessions.map((session) => session.toolsMs), sum, seconds)}`,
    figure(launches.map((launch) => launch.wallMs), sum, seconds),
    figure(first.map((launch) => launch.memoryPeakBytes), (values) => Math.max(...values), megabytes),
    figure(first.map((launch) => launch.processesPeak), (values) => Math.max(...values), String),
    figure(launches.map((launch) => launch.cpuMs), sum, seconds),
    `${sum(sessions.map((session) => session.costUsd)).toFixed(2)} USD`,
  ];
  return `| ${cells.join(" | ")} |`;
}

function report(roots: string[]): void {
  const runs = roots.flatMap((root) => WAYS.map((way) => join(root, `${way}.json`)).filter(existsSync)).map((path) => ({ path, records: JSON.parse(readFileSync(path, "utf8")) as Records }));
  if (runs.length === 0) throw new Error(`no records in ${roots.join(", ")}`);
  const header = "| role | way | succeeded | first request (median) | model + tools | launch to last reading | memory peak | process peak | agent CPU | cost |";
  const roles = [...new Set(runs.flatMap(({ records }) => records.sessions.map((session) => session.role)))].sort();
  const rows = roles.flatMap((role) => runs.map(({ records }) => roleRow(role, records))).filter((row) => row !== null);
  console.log([header, header.replace(/[^|]+/g, "---"), ...rows].join("\n"));
  for (const { path, records } of runs) {
    const longest = records.sessions.toSorted((a, b) => b.entries - a.entries)[0];
    console.log(`\n${records.way} (${path})`);
    console.log(`- plan ${records.isLanded ? "landed" : `did not land: ${records.failure}`} after ${seconds(records.elapsedMs)}; the landed test ${records.landedTest}`);
    console.log(`- cost ${sum(records.sessions.map((session) => session.costUsd)).toFixed(2)} USD`);
    // A pi-slot host runs in its agent's control group, so the agent CPU holds it already.
    const beside = Object.entries(records.cpuMs).filter(([kind]) => kind !== "pi-slot hosts");
    console.log(`- CPU beside the agents: ${beside.map(([kind, ms]) => `${kind} ${seconds(ms)}`).join(", ")}`);
    console.log(`- longest session: ${longest.role}, ${longest.entries} entries`);
    console.log(`- ${records.toolFailures.length} failed tool calls, ${records.providerEvents.length} provider events`);
  }
}

async function clean(root: string): Promise<void> {
  await endProcesses(root);
  for (const name of readdirSync(root, { withFileTypes: true })) if (name.isDirectory()) rmSync(join(root, name.name), { recursive: true, force: true });
}

async function main(args: string[]): Promise<void> {
  const [subcommand, ...rest] = args;
  const option = (name: string) => (rest.includes(name) ? rest[rest.indexOf(name) + 1] : undefined);
  const root = resolve(option("--root") ?? join(homedir(), ".cache", "factory-compare-ways", crypto.randomUUID().slice(0, 4)));
  if (subcommand === "run") {
    const way = option("--way") as AgentWay | undefined;
    if (way !== undefined && !WAYS.includes(way)) throw new Error(`--way takes ${WAYS.join(" or ")}, got ${way}`);
    for (const each of way === undefined ? WAYS : [way]) await runWay(root, each, rest.includes("--setup-only"));
    if (!rest.includes("--setup-only")) report([root]);
  } else if (subcommand === "probe") await probe(root);
  else if (subcommand === "report") report(rest.map((path) => resolve(path)));
  else if (subcommand === "clean") await clean(resolve(rest[0]));
  else if (subcommand === "collect") console.log(JSON.stringify(await collect(rest[0])));
  else if (subcommand === "inspect") console.log(JSON.stringify(await inspectTask(rest[0], rest[1])));
  else if (subcommand === "roles") {
    const { readRunFacts } = await import("../src/base/run-facts.ts");
    console.log(JSON.stringify((await readRunFacts("all")).launches.map((launch) => launch.role)));
  } else throw new Error("usage: compare-ways.ts run [--way pi|thread] [--root <dir>] [--setup-only] | probe --root <dir> | report <root>... | clean <root>");
  process.exit(0);
}

await main(process.argv.slice(2));
