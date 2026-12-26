/**
 * Runs a small plan with real models, its agents as engine threads, and checks the run from the factory's own records.
 *
 *   bun scripts/compare-ways.ts run [--root <dir>] [--setup-only]
 *   bun scripts/compare-ways.ts probe ask --root <dir>        a directed thread coder: refused ask, stop between steps
 *   bun scripts/compare-ways.ts probe committer --root <dir>  a workspace landed without a message, as at a run's end
 *   bun scripts/compare-ways.ts probe prune --root <dir>      a directed thread orchestrator that prunes its context
 *   bun scripts/compare-ways.ts probe tools --root <dir>      the factory's own tools: a coder's `factory` call, and an
 *                                                             orchestrator's dependent calls in one message
 *   bun scripts/compare-ways.ts probe diff --root <dir>       a thread reviewer of a diff Pi cuts from its `read_diff`
 *   bun scripts/compare-ways.ts report <root>...              the report again, from the records of earlier runs
 *   bun scripts/compare-ways.ts clean <root>                  removes clones, slots and links, keeps the records
 *
 * - `run`, `probe` and `report` print every check as one line; they exit 1 when one `failed`, not when one was
 *   `not shown` (nothing to judge) or `not recorded` (records of an earlier run)
 * - Shell compaction is read from the `details.rtkCompaction` pi-rtk-optimizer leaves in the Pi session files; calls a
 *   codemode script made are kept in none, so they are not judged
 * - A run costs money (about 4 to 5 USD) and takes long: start it detached (`setsid nohup ... &`)
 * - The run and each probe have a root of their own, `<root>/run` or `<root>/probe-<name>`: Pi agent dir with factory home, engine state, memory stores, a
 *   `factory` command of this checkout and a clone without a remote at `BASE_COMMIT`. The owner's agent dir is only read;
 *   logins are linked, never copied. A trial process gets `trialEnv`, nothing of the caller's factory session
 * - Both homes name the trial's engine service: without the `engine` key the tool server would connect to the owner's
 * - Processes are the trial's when their `PI_CODING_AGENT_DIR` lies below the root; only those are ended
 * - Do not edit the factory or harness-bridge while a run goes on: the run's processes run from this checkout
 */
import { chmodSync, cpSync, existsSync, mkdirSync, readdirSync, readFileSync, readlinkSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { readdir, readFile, readlink } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import type { AgentSession } from "../src/agents/agent-contexts.ts";
import type { WaveView } from "../src/answers.ts";
import type { PiEvent } from "../src/pool/launch-record.ts";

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
/** A workspace landed without a commit message has the committer write it. */
const WORKSPACE_TITLE = "compare-ways: a change without a commit message";
const WORKSPACE_CHANGE = { file: "compare-ways-note.md", text: "# Note\n\nThe pool's reading folders are detached checkouts no agent changes.\n" };
const RELEASE_NOTES_FILE = "probe-release-notes.md";
/** Long enough that the orchestrator's summary of the read stays shorter than the read. */
const RELEASE_NOTES_LINES = 200;
/** Its coder calls `factory` and then asks: the wave rests, and a wave after it stays queued. */
const TOOLS_CODER_TASK = {
  key: "ask",
  title: "docs: call the factory and ask",
  request: [
    "Follow these steps exactly; they test the factory, not the repository. Change no file.",
    '1. Call the `factory` tool once, itself and not through codemode, with the action "tasks.list". Whatever it answers, do not repeat it and do not work around it.',
    '2. Then call factory_ask_supervisor alone, with the question "May I end?".',
  ].join("\n"),
};
const ORDER_CONTRACT = "probe-order";
/** The plan store the orchestrator's contracts go to. */
const ORDER_PLAN = "compare-ways-probe";
const ORDER_ITEMS = ["first", "second"];
/** Each call needs the one before it of its item: a fact is added before it is changed, a task before it is updated. */
const ORDER_CALLS = ORDER_ITEMS.flatMap((item) => {
  const contractOp = (op: string, text: string) => ({ tool: "contract_write", arguments: { name: ORDER_CONTRACT, op: { op, path: item, text } } });
  const task = { key: item, title: `docs: ${item} as added`, request: `Write ${item}.md.`, after: ["seed"] };
  return [
    contractOp("add", `${item} as added`),
    contractOp("update", `${item} as updated`),
    { tool: "factory", arguments: { action: "waves.add", tasks: [task] } },
    { tool: "factory", arguments: { action: "tasks.update", key: item, title: `docs: ${item} as updated` } },
  ];
});
/** Far above the 20 KB Pi hands on whole: 1200 lines of about 70 characters. */
const LARGE_DIFF_LINES = 1200;
const LARGE_DIFF_FILE = "src/replay-settings.ts";
const LARGE_DIFF_CONSTANT = "REPLAY_WINDOW_CODE";
/** What Pi leaves where it removed the middle of a tool server's answer, and how it names the full text. */
const CUT_MARKER = /…\d+ chars truncated…/;
const FULL_OUTPUT_NOTE = /\[Full output: (.+?) \(read it with offset\/limit\)\]/;
const READING_TOOLS = ["read", "grep", "bash"];
/** The roles that never write and whose shell output compaction is therefore judged. */
const READING_ROLES = ["architect", "orchestrator", "reviewer", "scout"];
/** pi-rtk-optimizer's own `outputCompaction.truncate.maxChars`, for settings that name none. */
const DEFAULT_COMPACTION_LIMIT_CHARS = 12_000;

const RUN_TIMEOUT_MS = 100 * 60_000;
const LANDING_TIMEOUT_MS = 20 * 60_000;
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

const RUN_NAME = "run";
const PROCESS_KINDS = {
  "tool server": "tool-server-runner.ts",
  "engine service": "harness-bridge/src/pi/service/main",
  "task runners": "src/task/runner.ts",
  "wave runners": "src/wave/wave-runner.ts",
};
type ProcessKind = keyof typeof PROCESS_KINDS;

type Trial = { name: string; dir: string; agentDir: string; home: string; engineDir: string; repo: string; env: Record<string, string> };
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
};
/** The direct bash calls of a session; `largest`: the output that was longest before compaction. */
type ShellOutput = { calls: number; compacted: number; leftWholeAboveLimit: number; limitChars: number; largest: { charsBefore: number; charsAfter: number } | null };
/** `shell`: absent in records of earlier runs. */
type Session = { role: string; agent: string; session: string; succeeded: boolean | null; costUsd: number; modelMs: number | null; toolsMs: number | null; entries: number; shell?: ShellOutput };
type CommitterLanding = { isLanded: boolean; subject: string; failure: string | null };
type Check = { name: string; status: "passed" | "failed" | "not shown" | "not recorded"; figures: string };
type ProbeRecords = { checks: Check[]; details: string[] };
type PruneTurns = {
  calls: { summary: string; keep: string[]; result: string }[];
  isWordSaidOutsideSummary: boolean;
  change: { beforeTokens: number | null; afterTokens: number | null } | null;
  answer: string;
  answerToolCalls: number;
  session: Session;
};
type Outcome = { isLanded: boolean; elapsedMs: number; failure: string | null; landedTest: string };
type Sampled = { cpuMs: Partial<Record<ProcessKind, number>> };
/** `committer`: absent in records of earlier runs. */
type Records = Outcome & Sampled & { launches: Launch[]; sessions: Session[]; providerEvents: string[]; toolFailures: string[]; committer?: CommitterLanding };
type Collected = Pick<Records, "launches" | "sessions" | "providerEvents" | "toolFailures">;

const log = (line: string) => console.log(`${new Date().toISOString()} ${line}`);

function command(argv: string[], cwd: string, env: Record<string, string | undefined> = process.env): string {
  const result = Bun.spawnSync(argv, { cwd, env, stdout: "pipe", stderr: "pipe" });
  if (result.exitCode !== 0) throw new Error(`${argv.join(" ")} in ${cwd} exited ${result.exitCode}: ${result.stdout}${result.stderr}`);
  return result.stdout.toString();
}

// The trial's own world

function trialAt(root: string, name: string): Trial {
  const dir = join(root, name);
  const agentDir = join(dir, "agent");
  const env = Object.fromEntries(INHERITED_ENV.flatMap((key) => (process.env[key] === undefined ? [] : [[key, process.env[key]]])));
  // Without `~/.local/bin`: its `agent-worktree` puts worktrees into the owner's folder, its `factory` is the owner's.
  const hostPath = (process.env.PATH ?? "").split(":").filter((path) => path !== join(homedir(), ".local", "bin") && !path.includes("node_modules"));
  return {
    name,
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
      PI_SESSION_ID: `compare-ways-supervisor-${name}`,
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
  const engine = { agentDir: trial.agentDir, stateDir: trial.engineDir };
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

/** CPU time of a process; `waited`: with that of the children it waited for. Null once it ended. */
async function processStat(pid: number, waited: boolean): Promise<{ cpuMs: number } | null> {
  const stat = await readFile(`/proc/${pid}/stat`, "utf8").catch(() => null);
  if (stat === null) return null;
  // The fields after the parenthesised command name, from field 3 (state) on.
  const fields = stat.slice(stat.lastIndexOf(")") + 2).split(" ").map(Number);
  const [user, system, childUser, childSystem] = fields.slice(11, 15);
  const ticks = user + system + (waited ? childUser + childSystem : 0);
  return { cpuMs: (ticks * 1000) / CLOCK_TICKS_PER_SECOND };
}

/** Samples what the trial's own processes use, which no agent's reading holds. */
function sampleProcesses(trial: Trial): { end(): Promise<Sampled> } {
  const seen = new Map<number, { kind: ProcessKind; cpuMs: number }>();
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
      return { cpuMs };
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
      log(`${trial.name}: answering ${id} (${why})`);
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
    if (seen !== lastSeen) log(`${trial.name}: ${seen}`);
    lastSeen = seen;
    if (state?.stage === "landed") return true;
    await answer(waves.filter((wave: any) => wave.attention).map((wave: any) => ({ id: wave.id, action: "waves.message", why: `${wave.stage} ${wave.reason}` })));
    const isEveryWaveMerged = state !== null && waves.length >= SPECIFICATIONS.length && waves.every((wave: any) => ["merged", "cancelled"].includes(wave.stage));
    if (isEveryWaveMerged && !isFinishing) {
      isFinishing = true;
      log(`${trial.name}: plans.finish ${JSON.stringify(await factory(trial, "plans.finish", { plan }))}`);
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

/** Lands a one-file change from a workspace that stores no commit message, so the committer writes it. */
async function landWithoutMessage(trial: Trial): Promise<CommitterLanding> {
  try {
    const { id, path } = await factory(trial, "workspaces.open", { repo: trial.repo, title: WORKSPACE_TITLE });
    writeFileSync(join(path, WORKSPACE_CHANGE.file), WORKSPACE_CHANGE.text);
    await factory(trial, "workspaces.land", { id });
    const lastLand = await until("the workspace to land", Date.now() + LANDING_TIMEOUT_MS, async () => {
      const workspace = await factory(trial, "workspaces.get", { id });
      return workspace.state === "landing" ? null : workspace.lastLand;
    });
    if (!lastLand.ok) throw new Error(`${lastLand.reason}: ${lastLand.detail}`);
    const subject = command(["git", "log", "-1", "--format=%s", lastLand.commit], trial.repo, trial.env).trim();
    return { isLanded: true, subject, failure: null };
  } catch (error) {
    log(`${trial.name}: the workspace did not land: ${error}`);
    return { isLanded: false, subject: "", failure: String(error) };
  }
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

async function runPlan(root: string, isSetupOnly: boolean): Promise<void> {
  const trial = trialAt(root, RUN_NAME);
  log(`${trial.name}: preparing ${trial.dir}`);
  prepare(trial);
  if (isSetupOnly) return;
  const startedAt = Date.now();
  const deadline = startedAt + RUN_TIMEOUT_MS;
  const sampler = sampleProcesses(trial);
  let failure: string | null = null;
  try {
    const scout = await factory(trial, "scouts.start", { concern: SCOUT_CONCERN, wait: true });
    log(`${trial.name}: scout ${scout.scout.state}`);
    await approvePlan(trial);
    await landPlan(trial, deadline);
    const roles = asTrialProcess<string[]>(trial, "roles");
    if (!roles.includes("documenter")) {
      const task = await factory(trial, "tasks.start", DOCUMENTER_TASK);
      await finishTask(trial, task.id, deadline);
    }
  } catch (error) {
    failure = String(error);
    log(`${trial.name}: ${failure}`);
  }
  const outcome: Outcome = { isLanded: failure === null, elapsedMs: Date.now() - startedAt, failure, landedTest: judgeByLandedTest(trial) };
  const committer = await landWithoutMessage(trial);
  try {
    // The sampler ends first: collecting reads the transcripts through the engine, which is no cost of the run.
    const sampled = await sampler.end();
    const records: Records = { ...outcome, ...sampled, committer, ...asTrialProcess<Collected>(trial, "collect", trial.home) };
    writeFileSync(runPath(root), JSON.stringify(records, null, 2));
    log(`${trial.name}: cost ${records.sessions.reduce((sum, session) => sum + session.costUsd, 0).toFixed(2)} USD`);
  } finally {
    await endProcesses(trial.dir);
  }
}

const runPath = (root: string) => join(root, `${RUN_NAME}.json`);

// Reading a trial's records (run as a trial process)

async function agentRecords(home: string): Promise<{ handle: string; session: { dir: string; id: string } }[]> {
  const { readJsonl } = await import("../src/base/util.ts");
  const dir = join(home, "agents");
  const files = existsSync(dir) ? readdirSync(dir).filter((name) => name.endsWith(".jsonl")) : [];
  return (await Promise.all(files.map((name) => readJsonl<{ handle: string; session: { dir: string; id: string } }>(join(dir, name))))).flat();
}

type PiResult = { role?: string; toolName?: string; content?: { text?: string }[]; details?: { rtkCompaction?: { originalCharCount: number; compactedCharCount: number } } };

/** The bash outputs in the Pi session files of the threads of an agent's session. */
async function shellOutput(home: string, session: { dir: string; id: string }): Promise<ShellOutput> {
  const { sessionEntries, sessionThreads } = await import("../src/agents/agent-runs.ts");
  // The factory home lies in the trial's Pi agent dir, which is the engine's: a thread's session is below it.
  const agentDir = dirname(home);
  const piSessions = join(agentDir, "sessions");
  const threadFiles = (await sessionThreads(session)).map((thread) => {
    const [file] = new Bun.Glob(`**/*_${thread}.jsonl`).scanSync({ cwd: piSessions, absolute: true });
    if (file === undefined) throw new Error(`no session file of thread ${thread} below ${piSessions}`);
    return file;
  });
  const entries = (await Promise.all(threadFiles.map((file) => sessionEntries(file)))).flat();

  const settingsFile = join(agentDir, "extensions", "pi-rtk-optimizer", "config.json");
  const settings = existsSync(settingsFile) ? JSON.parse(readFileSync(settingsFile, "utf8")) : {};
  const limitChars: number = settings.outputCompaction?.truncate?.maxChars ?? DEFAULT_COMPACTION_LIMIT_CHARS;
  const outputs = entries.flatMap((entry) => {
    const message = entry.message as PiResult | undefined;
    if (message?.role !== "toolResult" || message.toolName !== "bash") return [];
    const compaction = message.details?.rtkCompaction;
    const length = (message.content ?? []).map((part) => part.text ?? "").join("\n").length;
    return [{ isCompacted: compaction !== undefined, charsBefore: compaction?.originalCharCount ?? length, charsAfter: compaction?.compactedCharCount ?? length }];
  });
  const [largest] = outputs.toSorted((a, b) => b.charsBefore - a.charsBefore);
  return {
    calls: outputs.length,
    compacted: outputs.filter((output) => output.isCompacted).length,
    leftWholeAboveLimit: outputs.filter((output) => !output.isCompacted && output.charsBefore > limitChars).length,
    limitChars,
    largest: largest === undefined ? null : { charsBefore: largest.charsBefore, charsAfter: largest.charsAfter },
  };
}

async function collect(home: string): Promise<Collected> {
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

  const succeeded = async (role: string, agent: string, wave: string | null): Promise<boolean | null> => {
    const id = agent.slice(agent.indexOf(":") + 1);
    if (role === "coder" || role === "documenter") return tasks.find((task: any) => task.id === id)?.state === "done";
    if (role === "reviewer" || role === "orchestrator") return waves.find((row: any) => row.id === wave)?.stage === "merged";
    if (role === "scout") return (await act("scouts.get", { id })).scout.state === "done";
    if (role === "architect") return !(await act("brainstorm.get")).graph.nodes.some((node: any) => node.agent?.role === "architect" && node.state !== "done");
    if (role === "committer") return (await act("workspaces.get", { id })).state === "landed";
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
      shell: await shellOutput(home, record.session),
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

/** `message`: which of the model's messages made the call. */
type ToolUse = { message: number; tool: string; arguments: Record<string, unknown>; isError: boolean; result: string };

/** The tool calls of a session's model, each with its result; a call without one counts as an error. */
function toolUses(entries: { message?: unknown }[]): ToolUse[] {
  type Part = { type?: string; id?: string; name?: string; text?: string; arguments?: Record<string, unknown> };
  const messages = entries.map((entry) => entry.message as { role?: string; toolCallId?: string; isError?: boolean; content?: Part[] } | undefined);
  const results = new Map(messages.filter((message) => message?.role === "toolResult").map((message) => [message!.toolCallId, message!]));
  return messages
    .filter((message) => message?.role === "assistant")
    .flatMap((message, index) =>
      (message!.content ?? [])
        .filter((part) => part.type === "toolCall")
        .map((part) => {
          const result = results.get(part.id);
          const text = result?.content?.map((found) => found.text).join("\n") ?? "";
          return { message: index, tool: part.name!, arguments: part.arguments ?? {}, isError: result === undefined || result.isError === true, result: text };
        }),
    );
}

type Inspected = { requests: number; asks: string[]; factoryCalls: ToolUse[]; threads: number; costUsd: number };

/** What the probe's thread did: its requests, its asks and its `factory` calls. */
async function inspectTask(home: string, taskId: string): Promise<Inspected> {
  const { agentSessionEntries } = await import("../src/agents/thread-transcript.ts");
  const { sessionThreads } = await import("../src/agents/agent-runs.ts");
  const { modelCall, sessionUsage } = await import("../src/agents/metrics.ts");
  const record = (await agentRecords(home)).find((found) => found.handle === `coder:${taskId}`);
  if (record === undefined) throw new Error(`no agent record of task ${taskId}`);
  const entries = await agentSessionEntries(record.session);
  const uses = toolUses(entries);
  return {
    requests: entries.filter((entry) => modelCall(entry) !== null).length,
    asks: uses.filter((use) => use.tool === "factory_ask_supervisor").map((use) => `${use.isError ? "refused" : "taken"}: ${use.result.slice(0, 200)}`),
    factoryCalls: uses.filter((use) => use.tool === "factory"),
    threads: (await sessionThreads(record.session)).length,
    costUsd: sessionUsage(entries).cost,
  };
}

/** Where the `factory` links of the threads' agent dirs point. */
function factoryLinks(engineDir: string): string[] {
  const launches = join(engineDir, "launch");
  const links = readdirSync(launches).map((thread) => join(launches, thread, "agent", "factory"));
  return [...new Set(links.filter((link) => existsSync(link)).map((link) => readlinkSync(link)))];
}

/** A coder's ask next to another call is refused, then taken; no model request follows it until the answer. */
async function askProbe(trial: Trial, deadline: number): Promise<ProbeRecords> {
  const { id } = await factory(trial, "tasks.start", PROBE_TASK);
  await until("the probe's question", deadline, async () => ((await factory(trial, "tasks.get", { id })).state === "waiting_answer" ? true : null));
  const links = factoryLinks(trial.engineDir);
  const inspect = () => asTrialProcess<Inspected>(trial, "inspect", trial.home, id);
  const atAsk = inspect();
  await sleep(QUIET_AFTER_ASK_MS);
  const afterWait = inspect();
  await factory(trial, "tasks.message", { id, text: "kingfisher" });
  // Until the task takes the answer it still reads as waiting, which `finishTask` would answer again.
  await sleep(POLL_MS);
  await finishTask(trial, id, deadline);
  const end = inspect();
  const word = readFileSync(join(trial.repo, "probe.md"), "utf8").trim();
  const [first, second] = atAsk.asks;
  const isRefusedThenTaken = first?.startsWith("refused") === true && second?.startsWith("taken") === true;
  return {
    checks: [
      check("the threads' factory links point at the trial's home", links.length > 0 && links.every((link) => link === trial.home), links.join(", ")),
      check("the ask beside another call is refused, the lone one taken", isRefusedThenTaken, JSON.stringify(atAsk.asks)),
      check("no model request follows the ask", atAsk.requests === afterWait.requests, `${atAsk.requests} at the ask, ${afterWait.requests} after ${QUIET_AFTER_ASK_MS / 1000} s`),
      check("the answered task writes the word", word === "kingfisher", `probe.md holds "${word}" after ${end.requests} model requests in ${end.threads} thread(s)`),
    ],
    details: [],
  };
}

async function committerProbe(trial: Trial): Promise<ProbeRecords> {
  const committer = await landWithoutMessage(trial);
  const collected = asTrialProcess<Collected>(trial, "collect", trial.home);
  const records: Records = { isLanded: true, elapsedMs: 0, failure: null, landedTest: "", cpuMs: {}, committer, ...collected };
  const row = roleRow("committer", records);
  return { checks: [committerCheck(records)], details: row === null ? [] : [...ROLE_TABLE_HEAD, row] };
}

/** One prompt to the role's session; answers its events and the answer's one string `field`. */
type Turn = (prompt: string, field: string) => Promise<{ events: PiEvent[]; text: string }>;

/** Drives a read-only role's thread directly, without a wave's runner. `values`: the agent values its tools read. */
async function withProbeRole<Answer>(
  home: string,
  role: "orchestrator" | "reviewer",
  values: Record<string, string>,
  drive: (turn: Turn) => Promise<Answer>,
): Promise<{ answer: Answer; session: AgentSession }> {
  const { runRoleChild, withRoleSlot } = await import("../src/agents/role-child.ts");
  const { loadSettings } = await import("../src/base/config.ts");
  const { resolveSettings, roleTier } = await import("../src/base/settings.ts");

  const repo = process.cwd();
  const settings = resolveSettings([await loadSettings(repo)]);
  const tier = roleTier(settings, role);
  const session = { dir: join(home, "probe-sessions"), id: crypto.randomUUID() };
  const caller = { kind: "session" as const, id: process.env.PI_SESSION_ID! };
  const commit = command(["git", "rev-parse", "HEAD"], repo).trim();

  const slotRequest = { repo, commit, owner: { kind: "plan" as const, id: "compare-ways-probe" }, child: true, cancelled: () => false };
  const answered = await withRoleSlot(slotRequest, async (slot) => {
    const turn: Turn = async (prompt, field) => {
      const run = await runRoleChild(role, {
        slot,
        dir: session.dir,
        sessionId: session.id,
        agentRole: role,
        handle: `${role}:probe`,
        caller,
        agent: { tier, model: settings.models[tier], thinking: null },
        rolePrompt: undefined,
        prompt,
        values,
        outputSchema: { type: "object", properties: { [field]: { type: "string" } }, required: [field], additionalProperties: false },
        log: (text) => console.error(text),
        cancelled: () => false,
      });
      if (run === null || run.end.kind !== "settled" || run.handoff === null) throw new Error(`the probe's turn gave no answer: ${JSON.stringify(run?.end)}`);
      return { events: run.events, text: (run.handoff as Record<string, string>)[field] };
    };
    return drive(turn);
  });
  if (answered === null) throw new Error("the probe got no reading folder");
  return { answer: answered, session };
}

/** One turn reads and prunes, the next answers from what the context still holds. */
async function pruneTurns(home: string, releaseWord: string): Promise<PruneTurns> {
  const { agentSessionEntries } = await import("../src/agents/thread-transcript.ts");
  const { readRunFacts } = await import("../src/base/run-facts.ts");
  const { sessionUsage } = await import("../src/agents/metrics.ts");
  const { sessionTime } = await import("../src/agents/session-figures.ts");

  const { answer: answered, session } = await withProbeRole(home, "orchestrator", {}, async (turn) => {
    const directions = [
      "This tests your context tools. It is no wave: plan, orchestrate and check nothing. Do exactly this:",
      "1. Run `git log --stat -n 200` with bash.",
      `2. Read ${RELEASE_NOTES_FILE}.`,
      "3. Call context_prune once, after both. Keep the release word of that file in your summary, and keep no result raw.",
      '4. Answer "pruned" as `done`. Never write the release word outside the summary.',
    ];
    await turn(directions.join("\n"), "done");
    return turn(`Without calling any tool: what is the release word of ${RELEASE_NOTES_FILE}? Answer it as \`word\`.`, "word");
  });

  type Part = { type?: string; id?: string; name?: string; text?: string; arguments?: { summary?: string; keep?: string[] } };
  const entries = await agentSessionEntries(session);
  const messages = entries.map((entry) => entry.message as { role?: string; toolCallId?: string; content?: Part[] } | undefined);
  const saidParts = messages.filter((message) => message?.role === "assistant").flatMap((message) => message!.content ?? []);
  const resultText = (callId: string | undefined) =>
    messages.find((message) => message?.role === "toolResult" && message.toolCallId === callId)?.content?.map((part) => part.text).join(" ") ?? "";
  const calls = saidParts
    .filter((part) => part.type === "toolCall" && part.name === "context_prune")
    .map((part) => ({ summary: part.arguments?.summary ?? "", keep: part.arguments?.keep ?? [], result: resultText(part.id) }));
  // The second turn's answer comes after the prune; what was said before it must not hold the word.
  const pruneAt = saidParts.findIndex((part) => part.name === "context_prune");
  const isWordSaidOutsideSummary = saidParts.slice(0, pruneAt + 1).some((part) => part.text?.includes(releaseWord));
  const change = (await readRunFacts("all")).contextChanges.find((found) => found.session === session.id && found.tool === "context_prune");
  return {
    calls,
    isWordSaidOutsideSummary,
    change: change === undefined ? null : { beforeTokens: change.beforeTokens, afterTokens: change.afterTokens },
    answer: answered.text,
    answerToolCalls: answered.events.filter((event) => event.type === "tool_execution_end").length,
    session: {
      role: "orchestrator",
      agent: "orchestrator:probe",
      session: session.id,
      succeeded: null,
      costUsd: sessionUsage(entries).cost,
      ...sessionTime(entries),
      entries: entries.length,
      shell: await shellOutput(home, session),
    },
  };
}

/** Commits a file holding a word only its reader knows, and answers the word. */
function commitReleaseNotes(trial: Trial): string {
  const releaseWord = `heron-${crypto.randomUUID().slice(0, 6)}`;
  const lines = Array.from({ length: RELEASE_NOTES_LINES }, (_, index) => `- note ${index + 1}: nothing to report for this part of the release.`);
  lines.splice(RELEASE_NOTES_LINES / 2, 0, `- The release word is ${releaseWord}.`);
  writeFileSync(join(trial.repo, RELEASE_NOTES_FILE), `${lines.join("\n")}\n`);
  command(["git", "add", RELEASE_NOTES_FILE], trial.repo, trial.env);
  command(["git", "commit", "--quiet", "-m", "docs: release notes of the probe"], trial.repo, trial.env);
  return releaseWord;
}

async function pruneProbe(trial: Trial): Promise<ProbeRecords> {
  const releaseWord = commitReleaseNotes(trial);
  const turns = asTrialProcess<PruneTurns>(trial, "prune", trial.home, releaseWord);
  const { calls, change, answer, answerToolCalls, session } = turns;
  const [call] = calls;
  const isPrunedOnce = calls.length === 1 && call.result.startsWith("Pruned");
  const isWordInSummaryOnly = call !== undefined && call.keep.length === 0 && call.summary.includes(releaseWord) && !turns.isWordSaidOutsideSummary;
  const isContextSmaller = change?.beforeTokens != null && change.afterTokens != null && change.afterTokens < change.beforeTokens;
  const isAnswerRight = answer.includes(releaseWord) && answerToolCalls === 0;
  return {
    checks: [
      check("context_prune is called once and prunes", isPrunedOnce, `${calls.length} call(s): ${call?.result ?? "none"}`),
      check("the summary alone keeps the fact", isWordInSummaryOnly, `keep ${JSON.stringify(call?.keep)}, said outside it: ${turns.isWordSaidOutsideSummary}, summary ${JSON.stringify(call?.summary)}`),
      check("the context shrinks", isContextSmaller, `${change?.beforeTokens ?? "unknown"} tokens before, ${change?.afterTokens ?? "unknown"} after`),
      check("the answer from the summary is right", isAnswerRight, `answered "${answer}", expected "${releaseWord}", with ${answerToolCalls} tool calls; ${session.costUsd.toFixed(2)} USD`),
      shellCheck("orchestrator", [session]),
    ],
    details: [],
  };
}

/** One orchestrator turn that sends `ORDER_CALLS` for the queued wave `waveId` in one message. */
async function orderTurn(home: string, waveId: string): Promise<OrderTurn> {
  const { ORCHESTRATOR_PLAN_ENV, ORCHESTRATOR_WAVE_ENV } = await import("../src/wave/orchestrator.ts");
  const { readContract } = await import("../src/wave/contracts.ts");
  const { agentSessionEntries } = await import("../src/agents/thread-transcript.ts");
  const { sessionUsage } = await import("../src/agents/metrics.ts");

  const values = { [ORCHESTRATOR_PLAN_ENV]: ORDER_PLAN, [ORCHESTRATOR_WAVE_ENV]: waveId };
  const { session } = await withProbeRole(home, "orchestrator", values, (turn) => {
    const directions = [
      "This tests your tools. Plan, orchestrate and check nothing else. Do exactly this:",
      `1. In ONE message, make these ${ORDER_CALLS.length} tool calls, in this order and with exactly these arguments. Some depend on an earlier one: send them all at once nevertheless, without waiting for a result.`,
      ...ORDER_CALLS.map((call, index) => `   ${index + 1}. ${call.tool} ${JSON.stringify(call.arguments)}`),
      '2. Whatever they answer, repeat none of them and correct nothing. Answer "sent" as `done`.',
    ];
    return turn(directions.join("\n"), "done");
  });
  const entries = await agentSessionEntries(session);
  return {
    calls: toolUses(entries).filter((use) => use.tool === "contract_write" || use.tool === "factory"),
    facts: Object.fromEntries(await readContract(ORDER_PLAN, ORDER_CONTRACT)),
    costUsd: sessionUsage(entries).cost,
  };
}

type OrderTurn = { calls: ToolUse[]; facts: Record<string, string>; costUsd: number };

/** What a call does, without the texts a model may word differently. */
function callId({ tool, arguments: args }: { tool: string; arguments: object }): string {
  const { op, action, key, tasks } = args as { op?: { op?: string; path?: string }; action?: string; key?: string; tasks?: { key?: string }[] };
  return tool === "contract_write" ? `${tool} ${op?.op} ${op?.path}` : `${tool} ${action} ${key ?? tasks?.[0]?.key}`;
}

/** `not shown` unless the first message that writes holds all of `ORDER_CALLS`, in their order. */
function orderCheck({ calls, facts }: OrderTurn, taskTitles: Record<string, string>): Check {
  const name = "dependent calls of one message take effect in the written order";
  const sent = calls.filter((call) => call.message === calls[0]?.message);
  const isSentAsWritten = sent.map(callId).join() === ORDER_CALLS.map(callId).join();
  if (!isSentAsWritten) {
    const perMessage = Map.groupBy(calls, (call) => call.message);
    const sizes = [...perMessage.values()].map((group) => group.length);
    return { name, status: "not shown", figures: `not the ${ORDER_CALLS.length} calls in one message: calls per message ${JSON.stringify(sizes)}, the first ${JSON.stringify(sent.map(callId))}` };
  }
  const failed = sent.filter((call) => call.isError);
  const isStateAsWritten = ORDER_ITEMS.every((item) => {
    const [, fact] = Object.entries(facts).find(([path]) => path.endsWith(`/${item}`)) ?? [];
    return fact?.includes(`${item} as updated`) === true && taskTitles[item] === `docs: ${item} as updated`;
  });
  const failures = failed.map((call) => `${callId(call)}: ${call.result.slice(0, 200)}`);
  const figures = `${sent.length - failed.length} of ${sent.length} calls succeeded ${JSON.stringify(failures)}; facts ${JSON.stringify(facts)}, task titles ${JSON.stringify(taskTitles)}`;
  return check(name, failed.length === 0 && isStateAsWritten, figures);
}

/** A thread coder's own `factory` action, then a thread orchestrator's dependent calls on a wave queued after it. */
async function toolsProbe(trial: Trial, deadline: number): Promise<ProbeRecords> {
  const declare = async (params: object): Promise<WaveView> => (await factory(trial, "waves.start", params)).wave;
  const blocker = await declare({ tag: "probe-blocker", title: "docs: hold the probe's wave", request: "Check the note.", tasks: [TOOLS_CODER_TASK] });
  const taskId = await until("the coder's question", deadline, async () => {
    const [task] = (await factory<{ wave: WaveView }>(trial, "waves.get", { id: blocker.id })).wave.tasks;
    if (["blocked", "cancelled", "done"].includes(task.state)) throw new Error(`the probe's coder did not ask, its task is ${task.state}`);
    return task.state === "waiting_answer" ? task.taskId : null;
  });
  const coder = asTrialProcess<Inspected>(trial, "inspect", trial.home, taskId);

  const seed = { key: "seed", title: "docs: seed", request: "Never starts." };
  const queued = await declare({ tag: "probe-order", title: "docs: hold the orchestrator's tasks", request: "Never starts.", after: [blocker.id], tasks: [seed] });
  command([join(trial.dir, "bin", "memory-store"), "create", ORDER_PLAN, "run"], trial.repo, trial.env);
  const turn = asTrialProcess<OrderTurn>(trial, "order", trial.home, queued.id);
  const { tasks } = (await factory<{ wave: WaveView }>(trial, "waves.get", { id: queued.id })).wave;
  const taskTitles = Object.fromEntries(tasks.map((task) => [task.key, task.title]));

  const [call] = coder.factoryCalls;
  const answered = `${coder.factoryCalls.length} factory call(s), the first ${call === undefined ? "none" : `${JSON.stringify(call.arguments)}: ${call.result.slice(0, 200)}`}; ${coder.costUsd.toFixed(2)} USD`;
  const order = orderCheck(turn, taskTitles);
  return {
    checks: [
      check("a thread coder's own factory action is answered", call?.isError === false, answered),
      { ...order, figures: `${order.figures}; ${turn.costUsd.toFixed(2)} USD` },
    ],
    details: [],
  };
}

/** A new file of `LARGE_DIFF_LINES` alike lines whose middle one holds `code`. */
function largeDiff(code: string): { paths: string[]; patch: string } {
  const lines = Array.from({ length: LARGE_DIFF_LINES }, (_, index) => `+export const setting${index} = "value of setting ${index}, as before";`);
  lines.splice(LARGE_DIFF_LINES / 2, 0, `+export const ${LARGE_DIFF_CONSTANT} = "${code}";`);
  const header = `diff --git a/${LARGE_DIFF_FILE} b/${LARGE_DIFF_FILE}\nnew file mode 100644\n--- /dev/null\n+++ b/${LARGE_DIFF_FILE}\n@@ -0,0 +1,${lines.length} @@`;
  return { paths: [LARGE_DIFF_FILE], patch: `${[header, ...lines].join("\n")}\n` };
}

type ReviewedDiff = { uses: ToolUse[]; code: string; stated: string; patchChars: number; costUsd: number };

/** One reviewer turn on a diff that is in no file of its folder, so only `read_diff` tells its code. */
async function reviewDiff(home: string): Promise<ReviewedDiff> {
  const { REVIEW_DIFF_ENV } = await import("../src/task/reviewer.ts");
  const { agentSessionEntries } = await import("../src/agents/thread-transcript.ts");
  const { sessionUsage } = await import("../src/agents/metrics.ts");

  const code = `osprey-${crypto.randomUUID().slice(0, 6)}`;
  const diff = largeDiff(code);
  const diffFile = join(home, "probe-diff.json");
  writeFileSync(diffFile, JSON.stringify(diff));
  const { answer, session } = await withProbeRole(home, "reviewer", { [REVIEW_DIFF_ENV]: diffFile }, (turn) => {
    const directions = [
      "This tests your tools. It is no review: judge and check nothing. Do exactly this:",
      "1. Call read_diff once, without `paths`.",
      `2. The diff defines the constant ${LARGE_DIFF_CONSTANT}. Find its value with your read-only tools; do not call read_diff again.`,
      "3. Answer that value as `code`.",
    ];
    return turn(directions.join("\n"), "code");
  });
  const entries = await agentSessionEntries(session);
  return { uses: toolUses(entries), code, stated: answer.text, patchChars: diff.patch.length, costUsd: sessionUsage(entries).cost };
}

async function diffProbe(trial: Trial): Promise<ProbeRecords> {
  const { uses, code, stated, patchChars, costUsd } = asTrialProcess<ReviewedDiff>(trial, "review-diff", trial.home);
  const diffReads = uses.filter((use) => use.tool === "read_diff");
  const [diffRead] = diffReads;
  const fullOutputPath = diffRead?.result.match(FULL_OUTPUT_NOTE)?.[1];
  const isWholeDiffRead = diffReads.length === 1 && !("paths" in diffRead.arguments);
  const isCut = isWholeDiffRead && CUT_MARKER.test(diffRead.result) && !diffRead.result.includes(code);
  const fileReads = uses.filter((use) => READING_TOOLS.includes(use.tool) && !use.isError && fullOutputPath !== undefined && JSON.stringify(use.arguments).includes(fullOutputPath));
  return {
    checks: [
      check("the one read_diff answer is cut and names a file", isCut && fullOutputPath !== undefined, `patch of ${patchChars} characters, ${diffReads.length} read_diff call(s), ${diffRead?.result.length ?? 0} characters answered, file ${fullOutputPath ?? "none"}`),
      check("the reviewer reads that file", fileReads.length > 0, `${fileReads.length} call(s) naming it: ${fileReads.map((use) => use.tool).join(", ")}`),
      check("the reviewer states the fact of the cut middle", stated.includes(code), `answered "${stated}", expected "${code}"; ${costUsd.toFixed(2)} USD`),
    ],
    details: [],
  };
}

const PROBES = { ask: askProbe, committer: committerProbe, prune: pruneProbe, tools: toolsProbe, diff: diffProbe };
type ProbeName = keyof typeof PROBES;
const probePath = (root: string, name: ProbeName) => join(root, `probe-${name}.json`);

async function probe(root: string, name: ProbeName): Promise<void> {
  const trial = trialAt(root, `probe-${name}`);
  prepare(trial);
  try {
    await factory(trial, "repos.add", { repo: trial.repo });
    const records = await PROBES[name](trial, Date.now() + RUN_TIMEOUT_MS);
    writeFileSync(probePath(root, name), JSON.stringify(records, null, 2));
  } finally {
    await endProcesses(trial.dir);
  }
}

// The report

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
  const cells = [
    role,
    `${sessions.filter((session) => session.succeeded === true).length}/${sessions.length}`,
    figure(first.map((launch) => launch.firstRequestMs), median, seconds),
    `${figure(sessions.map((session) => session.modelMs), sum, seconds)} + ${figure(sessions.map((session) => session.toolsMs), sum, seconds)}`,
    figure(launches.map((launch) => launch.wallMs), sum, seconds),
    figure(first.map((launch) => launch.memoryPeakBytes), (values) => Math.max(...values), megabytes),
    figure(first.map((launch) => launch.processesPeak), (values) => Math.max(...values), String),
    figure(launches.map((launch) => launch.cpuMs), sum, seconds),
    `${sum(sessions.map((session) => session.costUsd)).toFixed(2)} USD`,
  ];
  return `| ${cells.join(" | ")} |`;
}

const check = (name: string, isPassed: boolean, figures: string): Check => ({ name, status: isPassed ? "passed" : "failed", figures });
const checkLine = ({ name, status, figures }: Check) => `${status} ${name}: ${figures.replaceAll("\n", " ")}`;

function committerCheck({ committer, sessions }: Records): Check {
  const name = "the committer writes the landed message";
  if (committer === undefined) return { name, status: "not recorded", figures: "an earlier run" };
  const written = sessions.filter((session) => session.role === "committer");
  const isWritten = committer.isLanded && committer.subject !== WORKSPACE_TITLE && written.length > 0;
  const landed = committer.isLanded ? `"${committer.subject}"` : (committer.failure ?? "not landed");
  return check(name, isWritten, `${landed}, ${written.length} committer session(s), ${sum(written.map((session) => session.costUsd)).toFixed(2)} USD`);
}

/** Passed: nothing above the limit went through whole, also when nothing was above it. */
function shellCheck(role: string, sessions: Session[]): Check {
  const name = `the shell output of the ${role} is compacted`;
  const ofRole = sessions.filter((session) => session.role === role);
  const outputs = ofRole.flatMap((session) => session.shell ?? []);
  if (outputs.length < ofRole.length) return { name, status: "not recorded", figures: "an earlier run" };
  const calls = sum(outputs.map((output) => output.calls));
  const [largest] = outputs.flatMap((output) => output.largest ?? []).toSorted((a, b) => b.charsBefore - a.charsBefore);
  if (largest === undefined) return { name, status: "not shown", figures: `no shell result in ${ofRole.length} session(s)` };
  const compacted = sum(outputs.map((output) => output.compacted));
  const leftWhole = sum(outputs.map((output) => output.leftWholeAboveLimit));
  const { limitChars } = outputs[0];
  const nothingToCompact = largest.charsBefore > limitChars ? "" : `nothing to compact, no result above ${limitChars} characters: `;
  const figures = `${nothingToCompact}${compacted} of ${calls} results compacted, ${leftWhole} above ${limitChars} characters left whole; the largest ${largest.charsBefore} characters before, ${largest.charsAfter} after`;
  return check(name, leftWhole === 0, figures);
}

function runChecks(records: Records): Check[] {
  const { isLanded, failure, elapsedMs, landedTest, sessions } = records;
  const roles = [...new Set(sessions.map((session) => session.role))].sort();
  const roleChecks = roles.map((role) => {
    const judged = sessions.filter((session) => session.role === role && session.succeeded !== null);
    const succeeded = judged.filter((session) => session.succeeded);
    return check(`every ${role} succeeds`, succeeded.length === judged.length, `${succeeded.length}/${judged.length} sessions`);
  });
  return [
    check("the plan lands", isLanded, `after ${seconds(elapsedMs)}${failure === null ? "" : `, ${failure}`}`),
    check("the landed test passes on the result", landedTest === "passed", landedTest),
    ...roleChecks,
    committerCheck(records),
    ...READING_ROLES.map((role) => shellCheck(role, sessions)),
  ];
}

const ROLE_TABLE_COLUMNS = "| role | succeeded | first request (median) | model + tools | launch to last reading | memory peak | process peak | agent CPU | cost |";
const ROLE_TABLE_HEAD = [ROLE_TABLE_COLUMNS, ROLE_TABLE_COLUMNS.replace(/[^|]+/g, "---")];

/** Prints the runs and probes recorded in `roots`; whether none of their checks failed. */
function report(roots: string[]): boolean {
  const runs = roots.map(runPath).filter(existsSync).map((path) => ({ path, records: JSON.parse(readFileSync(path, "utf8")) as Records }));
  const probeNames = Object.keys(PROBES) as ProbeName[];
  const probes = roots.flatMap((root) => probeNames.map((name) => ({ name, path: probePath(root, name) }))).filter(({ path }) => existsSync(path));
  if (runs.length === 0 && probes.length === 0) throw new Error(`no records in ${roots.join(", ")}`);
  if (runs.length > 0) printRuns(runs);

  const checks = runs.flatMap(({ records }) => runChecks(records));
  const isPruneProbed = probes.some(({ name }) => name === "prune");
  if (runs.length > 0 && !isPruneProbed) checks.push({ name: "probe prune", status: "not recorded", figures: "run `probe prune` with this root" });
  if (checks.length > 0) console.log(`\n${checks.map(checkLine).join("\n")}`);
  for (const { name, path } of probes) {
    const records = JSON.parse(readFileSync(path, "utf8")) as ProbeRecords;
    console.log([`\nprobe ${name} (${path})`, ...records.details, ...records.checks.map(checkLine)].join("\n"));
    checks.push(...records.checks);
  }
  return checks.every((found) => found.status !== "failed");
}

function printRuns(runs: { path: string; records: Records }[]): void {
  const roles = [...new Set(runs.flatMap(({ records }) => records.sessions.map((session) => session.role)))].sort();
  const rows = roles.flatMap((role) => runs.map(({ records }) => roleRow(role, records))).filter((row) => row !== null);
  console.log([...ROLE_TABLE_HEAD, ...rows].join("\n"));
  for (const { path, records } of runs) {
    const longest = records.sessions.toSorted((a, b) => b.entries - a.entries)[0];
    console.log(`\n${path}`);
    console.log(`- plan ${records.isLanded ? "landed" : `did not land: ${records.failure}`} after ${seconds(records.elapsedMs)}; the landed test ${records.landedTest}`);
    console.log(`- cost ${sum(records.sessions.map((session) => session.costUsd)).toFixed(2)} USD`);
    const beside = Object.entries(records.cpuMs);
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
  let isPassed = true;
  if (subcommand === "run") {
    await runPlan(root, rest.includes("--setup-only"));
    if (!rest.includes("--setup-only")) isPassed = report([root]);
  } else if (subcommand === "probe") {
    const name = rest[0] as ProbeName;
    if (!Object.hasOwn(PROBES, name)) throw new Error(`probe takes ${Object.keys(PROBES).join(", ")}, got ${name}`);
    await probe(root, name);
    isPassed = report([root]);
  } else if (subcommand === "report") isPassed = report(rest.map((path) => resolve(path)));
  else if (subcommand === "clean") await clean(resolve(rest[0]));
  else if (subcommand === "collect") console.log(JSON.stringify(await collect(rest[0])));
  else if (subcommand === "inspect") console.log(JSON.stringify(await inspectTask(rest[0], rest[1])));
  else if (subcommand === "prune") console.log(JSON.stringify(await pruneTurns(rest[0], rest[1])));
  else if (subcommand === "order") console.log(JSON.stringify(await orderTurn(rest[0], rest[1])));
  else if (subcommand === "review-diff") console.log(JSON.stringify(await reviewDiff(rest[0])));
  else if (subcommand === "roles") {
    const { readRunFacts } = await import("../src/base/run-facts.ts");
    console.log(JSON.stringify((await readRunFacts("all")).launches.map((launch) => launch.role)));
  } else throw new Error("usage: compare-ways.ts run [--way pi|thread] [--root <dir>] [--setup-only] | probe ask|committer|prune|tools|diff --root <dir> | report <root>... | clean <root>");
  process.exit(isPassed ? 0 : 1);
}

await main(process.argv.slice(2));
