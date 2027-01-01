/**
 * The scenario kit: a factory run end to end in a temp dir of its own. Real git, the real runners, the real `pi` with
 * the real plugin; only the model is faked, by a local OpenAI-compatible server that answers from the scenario's script.
 * The agents are threads of an engine of the case's own, with its tool server.
 *
 * - `scenario(name, script, body)`: a `test` whose body gets a `Case`: its dir, a repo, `act` (= `callAction` with the
 *   repo as cwd and the case's origin), `until` (the notifier also looks once a second) and `wait` (`tasks.wait`), both
 *   until the scenario's deadline (`SCENARIO_TIMEOUT_MS` less `CLEANUP_MARGIN_MS`), the notices its origin got, the model calls seen. The environment
 *   (`PI_CODING_AGENT_DIR`, `HOME`, `GIGACHAD_MACHINE_FILE`, git identity, `PI_OFFLINE`) is the case's while the body runs, restored after; its
 *   runners, tool server and engine service (which ends its Pi processes) are stopped and the server closed
 * - A scenario waits with `wait` and `until`, never for a fixed shorter time: the scenarios run beside each other, and on
 *   a busy machine one cold start of a runner and its `pi` passes 30 s
 * - The model: a request that ends on a tool result asks `Setup.afterTool`, else is answered "done" (the turn ends); the
 *   result of `submit_verdict` is always answered "done", without asking. Any other request asks the script, with the role (`reviewer` when `submit_verdict` is offered, `orchestrator` when
 *   `contract_write` is, else `coder`), the text of the last message and the request. A script that returns nothing ends the turn
 * - A coder or orchestrator whose script handed over nothing is asked for it: the kit answers that ask with a `coder_done`
 *   that leaves a point open or with `CLOSING`, and keeps both requests from the script and from `calls`. An orchestrator's
 *   script needs that when a pool message reaches its running turn and the script only takes note of it
 * - A scripted verdict settles every earlier finding its review was given
 * - A script names tools as Pi does. A thread is offered the factory's tools as `mcp__factory__<name>`
 * - `orchestratedWaveTitle` reads which wave an orchestrating prompt is about, `addsOneTask` answers it; `addGoal` and
 *   `addRecord` write a brainstorm's records, `waveTitled` and `waveTask` find what became of them
 * - An orchestrator closes by the call `CLOSING`. The answer to that call reaches `afterTool` too: it must end the turn
 *   then (`isClosingAnswer`), or the orchestrator closes again and again
 * - A failed scenario is kept in `~/.cache/factory-scenario-failures/<time>-<pid>/` before its cleanup: `failure.json`
 *   (error, notices, model calls), `processes.txt` and `case/`, a copy of its dir. The newest `KEPT_FAILURES` stay
 */
import { CODER_DONE, ORCHESTRATION_DONE, SUBMIT_VERDICT, type Severity } from "agent-definitions/contracts";
import { missingHandOverPrompt } from "../agents/hand-over.ts";
import { registerRepo } from "../base/home.ts";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { test } from "bun:test";
import { callAction } from "../core.ts";
import { git, GIT_ENV, removeHome, restoreEnv, until } from "../base/base-test-kit.ts";
import { playedSettlements, setMachine, stopAllRunners, stopToolServer } from "../task/core-test-kit.ts";
import { stopService } from "../../../harness-bridge/src/pi/client.ts";
import { MESSAGE_TOOL_NAME } from "../agents/session-figures.ts";
import { SERVER_TOOL_PREFIX } from "../agents/thread-transcript.ts";
import { closeEngine } from "../base/engine.ts";
import { liveRunners } from "../task/launch.ts";
import { writeStore, type StoreSeed } from "../base/store-test-kit.ts";
import type { Notice } from "../notify/notify.ts";
import { startNotifier } from "../actions/notifier.ts";
import { listTasks } from "../task/tasks.ts";
import type { WaveFile } from "../wave/wave-record.ts";
import { listWaves, liveWaveRunners } from "../wave/wave-store.ts";

export type Role = "coder" | "reviewer" | "orchestrator";
export interface ModelCall {
  role: Role;
  /** The text of the last message (the prompt, a feedback, a notice). */
  prompt: string;
  /** The request's body as sent. */
  request: string;
  /** The request's `Authorization` header: the key the agent's Pi sent. */
  authorization?: string;
}
export type ToolCall = { name: string; args: Record<string, unknown> };
/** One assistant message: tool calls, or text that ends the turn. */
export type Reply = ToolCall[] | string;
export type Script = (call: ModelCall) => Reply | undefined | Promise<Reply | undefined>;

export interface Case {
  dir: string;
  /** A registered repo on `main` with `factory.yaml` (`gates: []` unless the scenario gives one, `render_map` per `Setup`, every tier on the fake model) and `a.txt`. */
  repo: string;
  origin: string;
  calls: ModelCall[];
  notices: Notice[];
  /** A factory action from `cwd`, the case's repository by default. */
  act(action: string, params?: Record<string, unknown>, cwd?: string): Promise<any>;
  /** A second repository `<dir>/<name>` with one commit and its own settings, like `repo`. */
  addRepo(name: string): Promise<string>;
  git(...args: string[]): string;
  /** Waits on `check` until `timeoutMs`, else until the scenario's deadline. */
  until(check: () => boolean | Promise<boolean>, timeoutMs?: number): Promise<void>;
  /** `tasks.wait` with `params`, until the scenario's deadline. */
  wait(params: Record<string, unknown>): Promise<any>;
}

/** Only ends a scenario that hangs: one that takes 45 s passes 105 s on a machine loaded five times over its cores. */
const SCENARIO_TIMEOUT_MS = 300_000;
/**
 * Time a scenario keeps after its last wait for its cleanup: the notifier's last look ends, `stopAll` gives each live
 * runner and the tool server up to 10 s to end after SIGTERM (`stopProcesses`) and stops the engine service with its Pi
 * processes, then `removeHome` deletes the case's dir.
 */
const CLEANUP_MARGIN_MS = 45_000;
/** How long the cleanup waits for the notifier's last look, a process that would outlive the scenario. */
const LAST_LOOK_WAIT_MS = 15_000;
/** How often a waiting scenario makes the notifier look, for what changed before it watched. */
const LOOK_INTERVAL_MS = 1000;
/** The least `timeoutMs` `tasks.wait` takes (`WAIT_TIMEOUT_MS`). */
const MIN_WAIT_MS = 1000;

const FAILURES_DIR = "factory-scenario-failures";
const KEPT_FAILURES = 10;

const ROOT = join(import.meta.dirname, "..", "..");
/** Every tier on the fake model, committed with each repo: the defaults name models Pi cannot reach offline. */
const FAKE_MODEL_SETTINGS = "settings:\n  models: { mini: fake/m, small: fake/m, big: fake/m, huge: fake/m }\n";
/**
 * The directory of the real `pi`, found once on the user's PATH and first on a case's PATH. Not a version manager's
 * shim (in a `shims` directory): it picks its version from HOME, which a case replaces with its own. Not this
 * repository's `node_modules/.bin`, which `bun run` puts first: its `pi` is the version the types are built against,
 * not the one the user runs.
 */
const isUsersPiDir = (dir: string): boolean => basename(dir) !== "shims" && !dir.endsWith("node_modules/.bin") && existsSync(join(dir, "pi"));
const PI_DIR = findUsersPiDir();

function findUsersPiDir(): string {
  const dir = (process.env.PATH ?? "").split(":").find(isUsersPiDir);
  if (dir === undefined) throw new Error("no `pi` on PATH to run the scenarios with");
  return dir;
}

interface Failure extends Pick<Case, "dir" | "notices" | "calls"> {
  name: string;
  error: unknown;
}

/** Keeps what shows where a scenario stood still, while its processes run. Only logs its own errors: the scenario's counts. */
function keepFailure({ name, dir, error, notices, calls }: Failure, failuresDir: string): void {
  try {
    const kept = join(failuresDir, `${Date.now()}-${process.pid}`);
    mkdirSync(kept, { recursive: true, mode: 0o700 }); // command lines of other processes can hold secrets
    const failure = { name, dir, error: Bun.inspect(error), notices, calls: calls.map(({ role, prompt }) => ({ role, prompt })) };
    writeFileSync(join(kept, "failure.json"), JSON.stringify(failure, null, 2));
    writeFileSync(join(kept, "processes.txt"), Bun.spawnSync(["ps", "-eo", "pid,ppid,etimes,time,stat,args", "--width", "400"]).stdout);
    const oldFailures = readdirSync(failuresDir).sort().slice(0, -KEPT_FAILURES);
    for (const oldFailure of oldFailures) rmSync(join(failuresDir, oldFailure), { recursive: true, force: true });
    const isCopied = Bun.spawnSync(["cp", "-a", dir, join(kept, "case")]).success;
    console.error(`scenario "${name}" kept in ${kept}${isCopied ? "" : ", its dir only in part"}`);
  } catch (keepingError) {
    console.error(`scenario "${name}" could not be kept:`, keepingError);
  }
}

export const write = (path: string, content: string): ToolCall => ({ name: "write", args: { path, content } });
export const bash = (command: string): ToolCall => ({ name: "bash", args: { command } });
/** A question of a coder in no orchestrated wave to its supervisor that pauses the task. */
export const askSupervisor = (question: string): ToolCall => ({ name: MESSAGE_TOOL_NAME, args: { action: "ask", to: "post:supervisor", message: question } });
export const verdict = (...findings: { file: string; severity: Severity; claim: string }[]): Reply => [
  { name: SUBMIT_VERDICT.name, args: { findings: findings.map((finding) => ({ line: null, failing_scenario: "the check fails", fix: "correct it", ...finding })) } },
];

/** The title of the wave that `prompt` asks its orchestrator to orchestrate, as the brief it names has it; undefined for any other prompt. */
export function orchestratedWaveTitle(prompt: string): string | undefined {
  const briefPath = prompt.match(/its brief is in (\S+),/)?.[1];
  if (briefPath === undefined) return undefined;
  return readFileSync(briefPath, "utf8").match(/^# Wave \S+: (.+)$/m)![1];
}
/** An orchestrator's one task of its wave; the default request is the one a scripted coder reads the title from. */
export const addsOneTask = (title: string, request = `BUILD ${title}`): ToolCall => ({ name: "factory", args: { action: "waves.add", tasks: [{ key: "x", title, request }] } });
/** An orchestrator's closing of a wave of one task. */
export const CLOSING: Reply = [
  { name: ORCHESTRATION_DONE.name, args: { summary: "one task", plan_complete: false, decisions: [{ key: "one-task", decision: "one task", reason: "one file" }] } },
];
/** Whether the tool result `prompt` answers a closing. */
export const isClosingAnswer = (prompt: string): boolean => prompt.startsWith(`${ORCHESTRATION_DONE.name}: `);
/** Whether an orchestrator is asked for its reviewed wave's texts, which it answers outside its conversation with `WAVE_TEXTS`. */
export const isAskedForWaveTexts = (prompt: string): boolean => prompt.includes("passed its review and is about to merge");
export const WAVE_COMMIT_TITLE = "feat: the file is there";
export const WAVE_TEXTS: Reply = JSON.stringify({
  entry: "- The file is there",
  summary: "The file is there",
  commit: { title: WAVE_COMMIT_TITLE, body: "The app lacked the file. It is there now." },
});

/** The coder writes the file its request names (`WRITE <path>`); the reviewer approves. */
export const writesNamed: Script = ({ role, prompt }) => {
  if (role === "reviewer") return verdict();
  const path = prompt.match(/WRITE (\S+)/)?.[1];
  return path === undefined ? undefined : [write(path, `${path}\n`)];
};


type Message = { role: string; content: unknown; tool_calls?: { function: { name: string } }[] };

const VERDICT_SERVER_TOOL = `${SERVER_TOOL_PREFIX}${SUBMIT_VERDICT.name}`;

/** Whether the tool calls answered last hold a verdict: the reviewer has nothing left to do. */
function isVerdictHandedOver(messages: Message[]): boolean {
  const lastCalls = messages.findLast((message) => message.role === "assistant")?.tool_calls ?? [];
  return lastCalls.some((call) => call.function.name === VERDICT_SERVER_TOOL);
}

function lastText(messages: Message[]): string {
  const content = messages.at(-1)?.content;
  if (typeof content === "string") return content;
  return Array.isArray(content) ? content.map((part: { text?: string }) => part.text ?? "").join("") : "";
}

function roleOffered(offered: Set<string>): Role {
  if (offered.has(VERDICT_SERVER_TOOL)) return "reviewer";
  return offered.has(`${SERVER_TOOL_PREFIX}contract_write`) ? "orchestrator" : "coder";
}

/** `reply`, its verdict settling every earlier finding that `brief` lists. */
function settlingEarlier(reply: Reply, brief: string): Reply {
  if (typeof reply === "string") return reply;
  const earlier = playedSettlements(brief);
  return reply.map((tool) => (tool.name === SUBMIT_VERDICT.name ? { ...tool, args: { ...tool.args, earlier } } : tool));
}

/** `reply` in the terms of the request: tools under the names it offers. */
function asOffered(reply: Reply, offered: Set<string>): Reply {
  if (typeof reply === "string") return reply;
  return reply.map((tool) => {
    const serverName = `${SERVER_TOOL_PREFIX}${tool.name}`;
    return offered.has(serverName) ? { ...tool, name: serverName } : tool;
  });
}

/** What an agent hands over when it is asked for a hand-over its script left out, by that ask. */
const ASKED_HAND_OVERS: Record<string, Reply> = {
  [missingHandOverPrompt(CODER_DONE.name)]: [{ name: CODER_DONE.name, args: { done: "what the script says", changes: [], open_points: ["the script handed over nothing"] } }],
  [missingHandOverPrompt(ORCHESTRATION_DONE.name)]: CLOSING,
};

/** The hand-over that the last user message asks for; undefined when it asks for none. */
function askedHandOver(messages: Message[]): Reply | undefined {
  const lastPrompt = lastText(messages.filter(({ role }) => role === "user"));
  return Object.entries(ASKED_HAND_OVERS).find(([ask]) => lastPrompt.includes(ask))?.[1];
}

function serveModel(script: Script, calls: ModelCall[], afterTool?: Script) {
  let n = 0;
  const chunk = (delta: unknown, finish: string | null) =>
    `data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 1, model: "m", choices: [{ index: 0, delta, finish_reason: finish }], ...(finish ? { usage: { prompt_tokens: 1000, completion_tokens: 100 } } : {}) })}\n\n`;
  return Bun.serve({
    port: 0,
    idleTimeout: 0, // a script may hold its answer back for longer than Bun's default of 10 s
    async fetch(request) {
      const text = await request.text();
      const body = JSON.parse(text) as { messages: Message[]; tools?: { function: { name: string } }[] };
      const offered = new Set((body.tools ?? []).map((tool) => tool.function.name));
      const call = { role: roleOffered(offered), prompt: lastText(body.messages), request: text, authorization: request.headers.get("authorization") ?? undefined };
      let reply: Reply | undefined;
      const isToolResult = body.messages.at(-1)?.role === "tool";
      const handOver = askedHandOver(body.messages);
      if (handOver !== undefined) reply = isToolResult ? undefined : handOver;
      else if (isToolResult) reply = isVerdictHandedOver(body.messages) ? undefined : await afterTool?.(call);
      else {
        calls.push(call);
        reply = await script(call);
      }
      const brief = body.messages.filter(({ role }) => role === "user").map((message) => lastText([message])).join("\n");
      reply = asOffered(settlingEarlier(reply ?? "done", brief), offered);
      const events =
        typeof reply === "string"
          ? [chunk({ role: "assistant", content: reply }, null), chunk({}, "stop")]
          : [
              chunk({ role: "assistant", tool_calls: reply.map((tool, index) => ({ index, id: `call_${++n}`, type: "function", function: { name: tool.name, arguments: JSON.stringify(tool.args) } })) }, null),
              chunk({}, "tool_calls"),
            ];
      return new Response(`${events.join("")}data: [DONE]\n\n`, { headers: { "content-type": "text/event-stream" } });
    },
  });
}

/** Adds a record to the open brainstorm and returns its id. */
export const addRecord = async (c: Case, record: "plan" | "specification", data: Record<string, unknown>): Promise<string> =>
  (await c.act("brainstorm.call", { record, op: "add", data })).item.id;

/** A goal of the plan `planName` that requires its title and nothing else. */
export const addGoal = (c: Case, planName: string, title: string, after: string[] = []): Promise<string> =>
  addRecord(c, "specification", { plan_name: planName, title, today: [], requirements: [title], constraints: [], after });

export async function waveTitled(c: Case, title: string): Promise<WaveFile> {
  const wave = (await listWaves({ repo: c.repo })).find(({ declaration }) => declaration.title === title);
  if (wave === undefined) throw new Error(`no wave "${title}"`);
  return wave;
}

/** The task `key` as `waves.get` answers it; undefined while the wave has none of that key. */
export const waveTask = async (c: Case, waveId: string, key: string): Promise<any> =>
  (await c.act("waves.get", { id: waveId })).wave.tasks.find((task: { key: string }) => task.key === key);

/** The events of `notices`: `<task|wave>:<id>:<event>`, each key without its count. */
export const events = (notices: Notice[]): string[] => notices.map((notice) => notice.key.split(":").slice(0, 3).join(":"));

/** Whether `notice` is a pool message; a question to the supervisor comes as one and as a notice of the factory. */
export const isPoolMessage = (notice: Notice): boolean => notice.key.startsWith("message:");

/** SIGTERM to the live runners of the task or wave `id`, as a host shutting down sends it. */
export async function terminate(id: string): Promise<void> {
  const record = (await listTasks()).find((task) => task.id === id);
  const pids = record === undefined ? await liveWaveRunners(id) : await liveRunners(record);
  if (pids.length === 0) throw new Error(`no runner of ${id}`);
  for (const pid of pids) process.kill(pid, "SIGTERM");
}

/**
 * Stops all the case started, each before what it uses: runners, then the tool server, then the engine service.
 * `closeEngine` also lets the next case connect: the test process keeps one engine connection, to the last case's engine.
 */
async function stopAll(engineStateDir: string): Promise<void> {
  try {
    await stopAllRunners();
  } finally {
    await closeEngine();
    await stopToolServer();
    await stopService(engineStateDir);
  }
}

export interface Setup {
  /** `factory.yaml` of the repo. */
  factory?: string;
  /** Whether a landing renders the module map (default false: the target's history holds no render commit). */
  renderMap?: boolean;
  /** The memory store `plan` (default: empty), behind the fake `memory-store` CLI on PATH. */
  store?: StoreSeed;
  /** Answers a request that ends on a tool result other than that of `submit_verdict` (default: "done"). */
  afterTool?: Script;
  /** Variables added to the case's environment, which an engine started by the test process gets too. */
  environment?: Record<string, string>;
  /** The fake model's `apiKey` in Pi's `models.json`; `$NAME` takes it from the variable of Pi's process (default: a literal). */
  modelKey?: string;
  /** The machine lacks what the scenario needs: it is skipped. */
  isSkipped?: boolean;
}

/**
 * A test that runs `body` in a case of its own with the model answering from `script`. Its waits end by its deadline,
 * `SCENARIO_TIMEOUT_MS` less `CLEANUP_MARGIN_MS` after its start, so the cleanup runs before the test's timeout cuts it off.
 */
export function scenario(name: string, script: Script, body: (c: Case) => Promise<void>, setup: Setup = {}): void {
  test.skipIf(setup.isSkipped ?? false)(
    name,
    async () => {
      const deadline = Date.now() + SCENARIO_TIMEOUT_MS - CLEANUP_MARGIN_MS;
      const timeLeftMs = () => Math.max(MIN_WAIT_MS, Math.round(deadline - Date.now()));
      const saved = { ...process.env };
      const dir = realpathSync(mkdtempSync(join(tmpdir(), "factory-scenario-")));
      const calls: ModelCall[] = [];
      const notices: Notice[] = [];
      const server = serveModel(script, calls, setup.afterTool);
      const agent = join(dir, "agent");
      mkdirSync(join(agent, "factory"), { recursive: true });
      writeFileSync(
        join(agent, "models.json"),
        JSON.stringify({ providers: { fake: { baseUrl: `http://127.0.0.1:${server.port}/v1`, api: "openai-completions", apiKey: setup.modelKey ?? "local", models: [{ id: "m", name: "m", reasoning: true, input: ["text"], cost: { input: 10, output: 10, cacheRead: 0, cacheWrite: 0 }, contextWindow: 100000, maxTokens: 1000 }] } } }),
      );
      writeFileSync(join(agent, "settings.json"), JSON.stringify({ defaultProvider: "fake", defaultModel: "m", packages: [ROOT] }));
      writeFileSync(join(agent, "factory", "models.yaml"), "- fake/m\n");
      const engineStateDir = join(dir, "engine");
      const engine = { agentDir: agent, stateDir: engineStateDir, piCommand: [join(PI_DIR, "pi")] };
      writeFileSync(join(agent, "factory", "agents.yaml"), Bun.YAML.stringify({ engine }));
      Object.assign(process.env, {
        HOME: dir,
        PI_CODING_AGENT_DIR: agent,
        PI_OFFLINE: "1",
        FACTORY_READING_FOLDERS: "64",
        ...GIT_ENV,
        ...setup.environment,
      });
      setMachine({}, dir);
      // The real `pi` first; never the real `agent-worktree`: the factory makes the worktree with git.
      const worktreeTool = dirname(Bun.which("agent-worktree") ?? "/nonexistent/x");
      process.env.PATH = [PI_DIR, ...(process.env.PATH ?? "").split(":")].filter((path) => path !== "" && path !== worktreeTool).join(":");
      process.env.MEMORY_STORE_ROOT = join(dir, "stores");
      writeStore(join(dir, "stores"), "plan", setup.store ?? { memories: {}, docs: {} });
      const addRepo = async (name: string): Promise<string> => {
        const path = join(dir, name);
        mkdirSync(path);
        git(path, "init", "--quiet", "-b", "main");
        writeFileSync(join(path, "a.txt"), "a\n");
        writeFileSync(join(path, "factory.yaml"), `${setup.factory ?? "gates: []\n"}render_map: ${setup.renderMap ?? false}\n${FAKE_MODEL_SETTINGS}`);
        git(path, "add", "-A");
        git(path, "commit", "--quiet", "-m", "init");
        await registerRepo(path);
        return path;
      };
      const repo = await addRepo("repo");
      const origin = crypto.randomUUID();
      const onError = (error: unknown) => console.error("scenario notifier:", error);
      const notifier = startNotifier({ origin, send: (_text, notice) => void notices.push(notice), onError, lastTurnAt: null, stopWaitMs: LAST_LOOK_WAIT_MS });
      let lastLookAt = 0;
      /** A look is a process of its own, and the notifier looks by itself once a file it watches changes. */
      const lookNowAndThen = async (): Promise<void> => {
        if (Date.now() - lastLookAt < LOOK_INTERVAL_MS) return;
        await notifier.look();
        lastLookAt = Date.now();
      };
      const act = (action: string, params: Record<string, unknown> = {}, cwd = repo) => callAction(action, params, { cwd, origin });
      try {
        await body({
          dir,
          repo,
          origin,
          calls,
          notices,
          act,
          addRepo,
          git: (...args) => git(repo, ...args),
          until: (check, ms = timeLeftMs()) => until(() => lookNowAndThen().then(check), ms),
          wait: (params) => act("tasks.wait", { ...params, timeoutMs: timeLeftMs() }),
        });
      } catch (error) {
        keepFailure({ name, dir, error, notices, calls }, join(saved.HOME ?? homedir(), ".cache", FAILURES_DIR));
        throw error;
      } finally {
        await notifier.stop();
        try {
          await stopAll(engineStateDir);
        } finally {
          server.stop(true);
          restoreEnv(saved);
          removeHome(dir);
        }
      }
    },
    SCENARIO_TIMEOUT_MS,
  );
}
