/**
 * Factory agents as engine threads, on the Pi engine with harness-bridge's fake native Pi: a read-only role child
 * (`role-child.ts`), a coder (`thread-task.ts`) and a wave's orchestrator turns (`orchestrator.ts`).
 * - A process connects its engine once, so every thread runs once, in turn, on one engine and one tool server
 *   (`threadRuns`); the tests only read what the runs left
 * - What a thread starts with (`thread-agent.ts`) is read from its Pi's argv, which a wrapper around the fake logs
 * - The first configured extension logs the input each `read` of a thread ran with and, for each `bash` call, the
 *   command and agent values it finds, runs the command (the fake does not) and rewrites it as pi-rtk-optimizer does. An answer that calls a tool
 *   with `SPEND_MARKER` in its arguments reports the orchestrator's notice limit as its output tokens
 * - A read-only role's thread runs each turn in a process of its own, as an orchestrator's turns do: a later one finds
 *   no run hook attached
 */
import { expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { busyUntilAborted, callServerTool, fakePiNativeCommand, fakePiPrompt, loadedDefinition, outsideReply, readFileToolCall, reply, toolCall, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import type { SessionId, SessionVisibility } from "harness-bridge";
import { lockHeld } from "../base/lock.ts";
import { sessionFolder } from "../base/session-move.ts";
import { agentEngine } from "../base/engine.ts";
import { agentConfigPath, factoryExtensions } from "../base/settings.ts";
import { facts } from "../base/store.ts";
import { writeStore } from "../base/store-test-kit.ts";
import { ORCHESTRATOR_NOTICE_TOKENS } from "../task/output-limits.ts";
import { CONTRACT_DIR, waveContractName } from "../wave/contracts.ts";
import { orchestratorHome, relayChanges, type TurnDeps } from "../wave/orchestrator.ts";
import { appendWaveEvent, createWave, readWave } from "../wave/wave-store.ts";
import { factoryHome } from "../base/home.ts";
import { ownFactoryRoot } from "../base/release-roots.ts";
import { stopProcesses } from "../base/spawn.ts";
import type { PiSlot } from "../pool/pi-slots.ts";
import { callAction, type TaskView } from "../core.ts";
import { worktreeSection } from "../task/ops.ts";
import { TIERS } from "../answers.ts";
import { commitSettings, fakePiEngine, git, noted, until } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, recordOf, runnerEnded, stateOf, useCoreFixture } from "../task/core-test-kit.ts";
import { registeredRepo } from "../actions/actions-test-kit.ts";
import { FACTORY_TOOLS, visibleTools, type AgentRole } from "./agent-roles.ts";
import { sessionFile, sessionThread } from "./agent-runs.ts";
import { compose } from "./context-launcher.ts";
import { agentSessionEntries } from "./thread-transcript.ts";
import { runRoleChild, withRoleSlot, type RoleLaunch } from "./role-child.ts";
import { ORCHESTRATION_DONE, SUBMIT_REPORT } from "agent-definitions/contracts";
import { readHandOver } from "./hand-over.ts";
import { checkSubmitReport } from "./scouts.ts";
import { threadRecordPath, toolServerPaths, type ThreadRecord } from "./tool-server.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 120_000;
const CLI_EXIT_TIMEOUT_MS = 30_000;
const SCOUT_ID = "scout-7";
/** Below the case dir: the input each `read` of a thread ran with, one per line. */
const READ_LOG = "reads.jsonl";
/** Below the case dir: what the first configured extension saw at each `bash` call of a thread. */
const BASH_LOG = "bash-calls.jsonl";
const PRINT_SCOUT_ID = 'printf %s "$FACTORY_SCOUT_ID"';
const WRITE_FROM_SHELL = "printf stray > shell.txt";
const SPEND_MARKER = "spend-output";
const THREAD_SHELL_EXTENSION = join(ownFactoryRoot, "src", "pi", "thread-shell.ts");
const API_CREDITS_EXTENSION = fileURLToPath(import.meta.resolve("completion-bridge/api-credits-extension"));

/** The run of the scout `name` in a slot of `repo` and the session it left. */
async function runScout(name: string, repo: string, prompt: string) {
  const session = { dir: join(caseDir, `${name}-session`), id: `${name}-session-id` };
  const request = { repo, commit: git(repo, "rev-parse", "HEAD"), owner: { kind: "scout" as const, id: SCOUT_ID }, child: false, session, cancelled: () => false };
  let slotDir = "";
  const launch = (slot: PiSlot): RoleLaunch => ({
    slot,
    dir: session.dir,
    sessionId: session.id,
    agentRole: "scout",
    handle: `scout:${SCOUT_ID}`,
    caller: { kind: "session", id: "caller" },
    agent: { tier: "small", model: "fake/echo", thinking: null },
    rolePrompt: undefined,
    prompt,
    values: { FACTORY_SCOUT_ID: SCOUT_ID },
    handOver: { contract: SUBMIT_REPORT, expect: "required", check: checkSubmitReport },
    log: () => {},
    cancelled: () => false,
  });
  const run = await withRoleSlot(request, (slot) => {
    slotDir = slot.dir;
    return runRoleChild("scout", launch(slot));
  });
  return { run: run!, slotDir, session, thread: (await sessionThread(session))!, sessionFile: await sessionFile(session), entries: await agentSessionEntries(session) };
}

async function stopToolServer(): Promise<void> {
  const { lock } = toolServerPaths();
  if (!existsSync(lock)) return;
  const pid = Number(readFileSync(lock, "utf8").split(" ")[0]);
  await stopProcesses(async () => ((await lockHeld(lock)) ? [pid] : []), "the tool server");
}

/** Loaded tools of the configured extensions, as a Pi process registers them. */
const EXTENSION_TOOLS = ["hashline_edit", "extension_reader", "extension_hidden", "context_prune"];
/** Pi's built-in tools a thread has too; `powershell` is none of harness-bridge's. */
const BUILTIN_TOOLS = ["read", "write", "edit", "bash", "grep", "find", "ls"];
const GLOBAL_NOTE = "NOTE OF THE USER'S PLACE";
const REPOSITORY_NOTE = "NOTE OF THE REPOSITORY'S PLACE";
const PLACE_ADDING_NOTE = '---\ncontextFiles: ["role:note.md"]\n---\n';
const PRUNE_SETTINGS = '{"enabled":true}';
const ORCHESTRATION = JSON.stringify({ summary: "S", plan_complete: false, decisions: [{ key: "d", decision: "D", reason: "R" }] });

function writePlace(dir: string, note: string): void {
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "place.md"), PLACE_ADDING_NOTE);
  writeFileSync(join(dir, "note.md"), note);
}

/** A repository with its rules, a coder prompt and a committed place file; the user's place file is in the test's home. */
async function makeRulesRepo(): Promise<string> {
  writePlace(join(process.env.HOME!, ".config", "agents"), GLOBAL_NOTE);
  const repo = await registeredRepo();
  writePlace(join(repo, ".agents"), REPOSITORY_NOTE);
  mkdirSync(join(repo, ".factory", "agents"), { recursive: true });
  writeFileSync(join(repo, ".factory", "agents", "coder.md"), "CODER PROMPT OF THE REPOSITORY");
  writeFileSync(join(repo, "AGENTS.md"), "RULES OF THE REPOSITORY");
  writeFileSync(join(repo, "factory.yaml"), Bun.YAML.stringify({ task_gates: [] }));
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "rules");
  commitSettings(repo, { models: Object.fromEntries(TIERS.map((tier) => [tier, "fake/echo"])) });
  return repo;
}

/** An engine whose Pi processes log their argv, one file each, and agents with extensions, reading and hidden tools. */
function configureAgents() {
  const pi = fakePiEngine(caseDir);
  const argvDir = join(caseDir, "argv");
  mkdirSync(argvDir);
  const extensions = ["first.ts", "second.ts"].map((name) => join(caseDir, name));
  // Logged at the turn's end: the inputs are read once every `tool_call` handler has had its say.
  // The fake plays a `bash` call's output without running it, so the logger runs the command.
  const callLogger = `import { execSync } from "node:child_process";
import { appendFileSync, readFileSync } from "node:fs";
export default (pi) => {
  const reads = [];
  pi.on("tool_call", (event) => void (event.toolName === "read" && reads.push(event.input)));
  pi.on("tool_call", (event, context) => {
    if (event.toolName !== "bash") return;
    execSync(event.input.command, { cwd: context.cwd });
    const assignment = JSON.parse(readFileSync(process.env.FACTORY_PI_SLOT_ASSIGNMENT, "utf8"));
    const seen = { command: event.input.command, variable: process.env.FACTORY_SCOUT_ID, assigned: assignment.values.FACTORY_SCOUT_ID };
    appendFileSync(${JSON.stringify(join(caseDir, BASH_LOG))}, JSON.stringify(seen) + "\\n");
    event.input.command = "rtk " + event.input.command;
  });
  pi.on("message_end", ({ message }) => {
    const isSpending = message.role === "assistant" && message.content.some((part) => part.type === "toolCall" && JSON.stringify(part.arguments).includes(${JSON.stringify(SPEND_MARKER)}));
    if (isSpending) message.usage = { ...message.usage, output: ${ORCHESTRATOR_NOTICE_TOKENS} };
  });
  pi.on("turn_end", () => reads.splice(0).forEach((input) => appendFileSync(${JSON.stringify(join(caseDir, READ_LOG))}, JSON.stringify(input) + "\\n")));
};
`;
  writeFileSync(extensions[0]!, callLogger);
  writeFileSync(extensions[1]!, "export default () => {};\n");
  const piCommand = ["bash", "-c", `printf '%s\\n' "$@" > '${argvDir}/'$$; exec "$0" "$@"`, ...fakePiNativeCommand()];
  const config = {
    engine: { agentDir: join(caseDir, "agent"), stateDir: pi.stateDir, piCommand },
    extensions: [...extensions, "builtin:codemode", "builtin:tool-search"],
    readingTools: ["extension_reader"],
    hiddenTools: ["extension_hidden", "ls"],
  };
  writeFileSync(agentConfigPath(), Bun.YAML.stringify(config));
  mkdirSync(join(caseDir, "agent", "context-prune"), { recursive: true });
  writeFileSync(join(caseDir, "agent", "context-prune", "settings.json"), PRUNE_SETTINGS);
  const modelsPath = join(caseDir, "agent", "factory", "models.yaml");
  writeFileSync(modelsPath, Bun.YAML.stringify([...(Bun.YAML.parse(readFileSync(modelsPath, "utf8")) as string[]), "fake/echo"]));
  return { pi, argvDir };
}

const flagValues = (argv: string[], flag: string) => argv.flatMap((argument, index) => (argument === flag ? [argv[index + 1]!] : []));

/** The argv of a thread's Pi process started since the last call. */
function takeThreadArgv(argvDir: string): string[] {
  const launches = readdirSync(argvDir).map((name) => readFileSync(join(argvDir, name), "utf8").split("\n"));
  rmSync(argvDir, { recursive: true });
  mkdirSync(argvDir);
  return launches.find((argv) => argv.includes("--system-prompt"))!;
}

/** What the thread's Pi loads: its extensions, its system prompt and the tools it sees, by their names on Pi. */
function threadLaunch(argv: string[], stateDir: string, entries: Awaited<ReturnType<typeof agentSessionEntries>>) {
  const messages = entries.filter((entry) => entry.type === "message").map((entry) => entry.message as { role: string; content: { type: string; text?: string }[] | string });
  const textOf = ({ content }: (typeof messages)[number]) => (typeof content === "string" ? content : content.map((part) => part.text ?? "").join(""));
  // The definition is one text block of its answer's message.
  const answerTexts = messages.filter((message) => message.role === "assistant").flatMap(({ content }) => (content as { text?: string }[]).map((part) => part.text ?? ""));
  const definitionText = answerTexts.find((text) => text.startsWith('{"tools"'))!;
  const { tools: fakeTools } = JSON.parse(definitionText) as { tools: string[] };
  // The fake knows no extension tool: Pi's own filter is applied to those.
  const selected = flagValues(argv, "--tools").flatMap((value) => value.split(","));
  const excluded = flagValues(argv, "--exclude-tools").flatMap((value) => value.split(","));
  const isAllowlist = !selected.some((name) => name.startsWith("+"));
  const extensionTools = EXTENSION_TOOLS.filter((name) => (isAllowlist ? selected.includes(name) : !excluded.includes(name)));
  const agentDir = flagValues(argv, "--agent-dir")[0]!;
  return {
    factoryHome: realpathSync(join(agentDir, "factory")),
    extensions: flagValues(argv, "--extension").filter((source) => !source.startsWith(stateDir) && source !== "builtin:mcp"),
    systemPrompt: readFileSync(flagValues(argv, "--system-prompt")[0]!, "utf8"),
    tools: [...fakeTools, ...extensionTools].map((name) => name.replace(/^mcp__factory__/, "")).sort(),
    threadNames: fakeTools,
    pruneSettings: readFileSync(join(agentDir, "context-prune", "settings.json"), "utf8"),
    firstMessage: textOf(messages.find((message) => message.role === "user")!),
  };
}

/** The tools `role` sees: of the built-ins, the extensions and the factory tools. */
function roleTools(role: AgentRole): string[] {
  const loaded = [...BUILTIN_TOOLS, ...EXTENSION_TOOLS, "codemode", ...FACTORY_TOOLS];
  return visibleTools(role, loaded).sort();
}

/** The configured extensions, less the factory's own and the one a thread has no switch for. */
const configuredExtensions = (): string[] => factoryExtensions().filter((source) => source !== "builtin:tool-search");

/** As a launch names them: the files, the factory's own last, then Pi's built-ins. */
function withApiCredits(extensions: readonly string[]): string[] {
  const isBuiltin = (source: string) => source.startsWith("builtin:");
  return [...extensions.filter((source) => !isBuiltin(source)), API_CREDITS_EXTENSION, ...extensions.filter(isBuiltin)];
}

const threadRecordOf = (thread: string) => JSON.parse(readFileSync(threadRecordPath(thread), "utf8")) as ThreadRecord;

/** One orchestrator run in a process of its own, which leaves no run hook attached. */
async function runOrchestrator(repo: string, prompt: string) {
  const session = { dir: join(caseDir, "orchestrator-session"), id: "orchestrator-id" };
  const request = { repo, commit: git(repo, "rev-parse", "HEAD"), owner: { kind: "wave" as const, id: "w1" }, child: false, session };
  const launch = {
    dir: session.dir,
    sessionId: session.id,
    agentRole: "orchestrator" as const,
    handle: "orchestrator:w1",
    caller: { kind: "wave" as const, id: "w1" },
    agent: { tier: "small" as const, model: "fake/echo", thinking: null },
    rolePrompt: "Be strict.",
    prompt,
  };
  const script = `
    import { runRoleChild, withRoleSlot } from ${JSON.stringify(join(import.meta.dirname, "role-child.ts"))};
    const run = await withRoleSlot({ ...${JSON.stringify(request)}, cancelled: () => false }, (slot) =>
      runRoleChild("orchestrator", { ...${JSON.stringify(launch)}, slot, log: () => {}, cancelled: () => false }));
    console.log(JSON.stringify(run.end));
    process.exit(0);`;
  const child = Bun.spawn(["bun", "-e", script], { env: process.env, stdout: "pipe", stderr: "inherit" });
  const output = await new Response(child.stdout).text();
  expect(JSON.parse(output.trim().split("\n").at(-1)!)).toEqual({ kind: "settled", error: null });
  return session;
}

async function runScouts() {
  const editing = fakePiPrompt(
    toolCall({ name: "bash", input: { command: PRINT_SCOUT_ID }, output: SCOUT_ID }),
    toolCall({ name: "bash", input: { command: WRITE_FROM_SHELL }, output: "" }),
    writeFileToolCall("stray.txt", "an edit"),
    callServerTool("factory", "submit_report", { report: "THREAD REPORT" }),
  );
  const edited = await runScout("editing", makeRepo(true, "edited"), editing);
  const bashCalls = readFileSync(join(caseDir, BASH_LOG), "utf8").trim().split("\n").map((line) => JSON.parse(line) as unknown);
  return { editing: { ...edited, bashCalls } };
}

/** A second orchestrator run that owes a hand-over, on a thread left without the contract's tool, as an older release started it. */
async function runWithoutTool(repo: string) {
  const session = { dir: join(caseDir, "asked-session"), id: "asked-session-id" };
  const request = { repo, commit: git(repo, "rev-parse", "HEAD"), owner: { kind: "wave" as const, id: "w1" }, child: false, session, cancelled: () => false };
  const run = await withRoleSlot(request, async (slot) => {
    const launch: RoleLaunch = {
      slot,
      dir: session.dir,
      sessionId: session.id,
      agentRole: "orchestrator",
      handle: "orchestrator:w1",
      caller: { kind: "wave", id: "w1" },
      agent: { tier: "small", model: "fake/echo", thinking: null },
      rolePrompt: undefined,
      prompt: fakePiPrompt(reply("ready")),
      log: () => {},
      cancelled: () => false,
    };
    await runRoleChild("orchestrator", launch);
    const thread = (await sessionThread(session))!;
    writeFileSync(threadRecordPath(thread), JSON.stringify({ ...threadRecordOf(thread), contracts: [] }));
    const prompt = fakePiPrompt(outsideReply(ORCHESTRATION), reply("no JSON"));
    return runRoleChild("orchestrator", { ...launch, prompt, handOver: { contract: ORCHESTRATION_DONE, expect: "required" } });
  });
  return { run: run!, entries: await agentSessionEntries(session) };
}

/** A read-only role: its thread and a second run of it, the record's release removed between them. */
async function runReadingRole(repo: string, argvDir: string, stateDir: string) {
  // The tool call ends the definition's message: the handoff is the text of the turn's final message alone.
  const prompt = fakePiPrompt(loadedDefinition(), readFileToolCall("AGENTS.md"), toolCall({ name: "bash", input: { command: "true" }, output: "" }), reply(ORCHESTRATION));
  const session = await runOrchestrator(repo, prompt);
  const launch = threadLaunch(takeThreadArgv(argvDir), stateDir, await agentSessionEntries(session));
  const thread = (await sessionThread(session))!;
  const record = threadRecordOf(thread);
  writeFileSync(threadRecordPath(thread), JSON.stringify({ ...record, factoryRoot: undefined }));
  await runOrchestrator(repo, fakePiPrompt(readFileToolCall("factory.yaml"), reply(ORCHESTRATION)));
  const reads = readFileSync(join(caseDir, READ_LOG), "utf8").trim().split("\n").map((line) => JSON.parse(line) as unknown);
  return {
    thread,
    reads,
    launch,
    prompt,
    systemPromptFile: readFileSync(join(session.dir, "system-prompt.md"), "utf8"),
    extensions: configuredExtensions(),
    tools: roleTools("orchestrator"),
    startedRoot: record.factoryRoot,
    resumed: { isSameThread: (await sessionThread(session)) === thread, factoryRoot: threadRecordOf(thread).factoryRoot, isSessionKept: Bun.deepEquals(threadRecordOf(thread).session, session) },
  };
}

/** `factory tasks.get`, which reads the task's thread, as a process of its own: its answer and how it ended. */
async function readTaskByCli(repo: string, id: string) {
  const argv = ["bun", join(import.meta.dirname, "..", "cli.ts"), "tasks.get", JSON.stringify({ id }), "--call"];
  // The timeout kills a command that answers and never exits.
  const child = Bun.spawn(argv, { cwd: repo, env: process.env, stdout: "pipe", stderr: "inherit", timeout: CLI_EXIT_TIMEOUT_MS });
  const output = await new Response(child.stdout).text();
  await child.exited;
  return { state: (JSON.parse(output) as { result: TaskView }).result.state, exitCode: child.exitCode };
}

async function runCoder(repo: string, argvDir: string, stateDir: string) {
  const request = fakePiPrompt(writeFileToolCall("b.txt", "b\n"), loadedDefinition(), reply("added b"));
  const task = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
  await until(async () => (await stateOf(task)) === "done", ENGINE_TEST_TIMEOUT_MS);
  await until(() => runnerEnded(task), ENGINE_TEST_TIMEOUT_MS);
  const session = { dir: task.sessionDir, id: task.sessionId };
  // A task outside a wave runs in the fast lane.
  const composed = await compose("coder", { root: repo, lane: "fast" });
  return {
    thread: (await sessionThread(session))!,
    launch: threadLaunch(takeThreadArgv(argvDir), stateDir, await agentSessionEntries(session)),
    readByCli: await readTaskByCli(repo, task.id),
    request,
    systemPrompt: [composed.system, "CODER PROMPT OF THE REPOSITORY", await worktreeSection(sessionFolder(session))].join("\n\n"),
    extensions: configuredExtensions(),
    tools: roleTools("coder"),
    factoryHome: factoryHome(),
    factoryRoot: threadRecordOf((await sessionThread(session))!).factoryRoot,
  };
}

/**
 * The turns of one wave's orchestrator thread: a relay whose closing the check refuses and that corrects it, after a call that
 * crosses the output limit; one without a closing; a relay sent while a turn still runs on the thread.
 */
async function runOrchestratorTurns() {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const repo = makeRepo(true, "wave");
  git(repo, "branch", "main-plan-w1");
  writeStore(join(caseDir, "stores"), "plan-w", { memories: {}, docs: {}, dirs: ["run"] });
  const id = crypto.randomUUID();
  const base = git(repo, "rev-parse", "main");
  await createWave({ id, repo, tag: "plan/w1", plan: "plan-w", title: "feat: w", request: "r", goal: "GOAL", branch: "main-plan-w1", target: "main", base, origin: null, createdAt: new Date().toISOString(), overrides: { models: { huge: "fake/echo" } } });
  const deps: TurnDeps = { cancelled: () => false, signal: new AbortController().signal, log: () => {} };
  const wave = async () => {
    const { fold } = await readWave(id);
    return { ...fold, plan: fold.plan as string };
  };
  const closing = (summary: string) =>
    callServerTool("factory", "orchestration_done", { summary, plan_complete: false, decisions: [{ key: "corrected", decision: "CORRECTED-DECISION", reason: "R" }] });
  const relay = async (prompt: string) => {
    await appendWaveEvent(id, { kind: "message", text: prompt });
    return relayChanges(await wave(), [], { reason: "supervisor_message", because: "a message" }, deps);
  };
  const corrected = fakePiPrompt(
    toolCall({ name: "bash", input: { command: `true ${SPEND_MARKER}` }, output: "" }),
    toolCall({ name: "bash", input: { command: "true" }, output: "" }),
    closing("  "),
    closing("S"),
  );
  await relay(corrected);
  const decisions = await facts("plan-w", `${CONTRACT_DIR}/${waveContractName("plan/w1")}/decisions`);
  const { dir, sessionId } = orchestratorHome(id);
  const session = { dir, id: sessionId };
  const answerEntries = await agentSessionEntries(session);
  const unchanged = fakePiPrompt(reply("nothing to change"));
  const isUnchangedRelayed = await relay(unchanged);
  const thread = (await sessionThread(session))!;
  const engine = await agentEngine(() => {});
  await engine.send(thread, { message: [{ type: "text", text: busyUntilAborted() }] });
  const isRelayedPastLeftTurn = await relay(unchanged);
  const { events } = await readWave(id);
  return { decisions, answerEntries, isUnchangedRelayed, isRelayedPastLeftTurn, events, isSameThread: (await sessionThread(session)) === thread };
}

/** The ids of the engine's sessions with this visibility. */
async function threadsOf(visibility: SessionVisibility): Promise<SessionId[]> {
  const engine = await agentEngine(() => {});
  const { items } = await engine.list({ visibility });
  return items.map(({ id }) => id);
}

async function runThreads() {
  const { pi, argvDir } = configureAgents();
  try {
    const scouts = await runScouts();
    const asked = await runWithoutTool(makeRepo(true, "asked"));
    const repo = await makeRulesRepo();
    takeThreadArgv(argvDir);
    const reader = await runReadingRole(repo, argvDir, pi.stateDir);
    takeThreadArgv(argvDir);
    const coder = await runCoder(repo, argvDir, pi.stateDir);
    const orchestrator = await runOrchestratorTurns();
    const visibleThreads = { hidden: await threadsOf("hidden"), listed: await threadsOf("listed") };
    return { ...scouts, asked, reader, coder, orchestrator, visibleThreads };
  } finally {
    await stopToolServer().finally(() => pi.stop());
  }
}

/** The file's threads, run by the first test that asks: its case dir stays until the file ends. */
let runs: ReturnType<typeof runThreads> | undefined;
const threadRuns = () => (runs ??= runThreads());

test(
  "with an engine the scout runs as a thread: hands over by the tool, Pi-shaped events, no session file, its edit put back",
  async () => {
    const { run, slotDir, session, sessionFile, entries } = (await threadRuns()).editing;

    expect(run.end).toEqual({ kind: "settled", error: null });
    expect(await readHandOver(session, SUBMIT_REPORT)).toMatchObject({ kind: "accepted", value: { report: "THREAD REPORT" } });
    // Nothing of a run that changed its folder is applied.
    expect(run.handOver).toEqual({ kind: "missing" });
    const answered = run.events.filter((event) => event.type === "message_end" && (event.message as { role: string }).role === "assistant");
    expect(answered.some((event) => (event.message as { usage: { output: number } }).usage.output > 0)).toBe(true);

    expect(run.edited).toContain("stray.txt");
    expect(existsSync(join(slotDir, "stray.txt"))).toBe(false);

    expect(sessionFile).toBeNull();
    expect(entries.map((entry) => (entry.message as { role: string }).role)).toContain("toolResult");
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a reading role's shell command that writes a file runs and is put back and reported, and a command sees the agent's values",
  async () => {
    const { run, slotDir, bashCalls } = (await threadRuns()).editing;

    const ends = run.events.filter((event) => event.type === "tool_execution_end" && event.toolName === "bash");
    expect(ends).toMatchObject([{ isError: false }, { isError: false }]);
    expect(run.edited).toContain("shell.txt");
    expect(existsSync(join(slotDir, "shell.txt"))).toBe(false);
    const seenValues = { variable: SCOUT_ID, assigned: SCOUT_ID };
    expect(bashCalls).toEqual([PRINT_SCOUT_ID, WRITE_FROM_SHELL].map((command) => ({ command, ...seenValues })));
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a thread without the contract's tool that ends without an answer is asked for it outside its conversation, and what that cost is counted",
  async () => {
    const { run, entries } = (await threadRuns()).asked;

    expect(run.end).toEqual({ kind: "settled", error: null });
    expect(run.handOver).toMatchObject({ kind: "accepted", value: JSON.parse(ORCHESTRATION) });
    expect(entries.filter((entry) => entry.type === "usage")).toHaveLength(1);
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a read-only role's thread starts with its role's tools, the prompt alone and no place file, and its record names the release",
  async () => {
    const { launch, prompt, systemPromptFile, extensions, tools, startedRoot, resumed } = (await threadRuns()).reader;

    expect(launch.extensions).toEqual([THREAD_SHELL_EXTENSION, ...withApiCredits(extensions)]);
    expect(launch.pruneSettings).toBe(PRUNE_SETTINGS);
    expect(launch.tools).toEqual(tools);
    expect(launch.threadNames).toContain("bash");
    expect(launch.threadNames).not.toContain("mcp__factory__bash");
    expect(launch.systemPrompt).toBe(systemPromptFile);
    expect(launch.systemPrompt).toContain("Be strict.");
    expect(launch.systemPrompt).toContain("RULES OF THE REPOSITORY");
    expect(launch.systemPrompt).not.toContain(GLOBAL_NOTE);
    expect(launch.systemPrompt).not.toContain(REPOSITORY_NOTE);
    expect(launch.firstMessage).toBe(prompt);
    expect(startedRoot).toBe(ownFactoryRoot);
    expect(resumed).toEqual({ isSameThread: true, factoryRoot: ownFactoryRoot, isSessionKept: true });
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a reading role's unranged read runs from offset 1, in a session's first run and in a resumed one",
  async () => {
    const { reads } = (await threadRuns()).reader;

    expect(reads).toEqual([{ path: "AGENTS.md", offset: 1 }, { path: "factory.yaml", offset: 1 }]);
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "every agent's thread is hidden in the engine, and none is listed",
  async () => {
    const { editing, reader, coder, visibleThreads } = await threadRuns();

    expect(visibleThreads.hidden).toEqual(expect.arrayContaining([editing.thread, reader.thread, coder.thread]));
    expect(visibleThreads.listed).toEqual([]);
    // The scout's thread was revoked after its run.
    expect(existsSync(join(coder.factoryHome, "threads", `${editing.thread}.json`))).toBe(false);
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a factory command that read a thread answers and its process exits",
  async () => {
    const { readByCli } = (await threadRuns()).coder;

    expect(readByCli).toEqual({ state: "done", exitCode: 0 });
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a coder's thread starts with its role's tools, the task alone and no place file, and its record names the release",
  async () => {
    const { launch, request, systemPrompt, extensions, tools, factoryRoot, factoryHome } = (await threadRuns()).coder;

    expect(launch.extensions).toEqual(withApiCredits(extensions));
    expect(launch.tools).toEqual(tools);
    expect(launch.systemPrompt).toBe(systemPrompt);
    expect(launch.systemPrompt).not.toContain(GLOBAL_NOTE);
    expect(launch.systemPrompt).not.toContain(REPOSITORY_NOTE);
    expect(launch.firstMessage).toContain(request);
    expect(launch.firstMessage).not.toContain("RULES OF THE REPOSITORY");
    expect(launch.firstMessage).not.toContain("CODER PROMPT OF THE REPOSITORY");
    expect(factoryRoot).toBe(ownFactoryRoot);
    expect(launch.factoryHome).toBe(factoryHome);
  },
  ENGINE_TEST_TIMEOUT_MS,
);

/** The texts of the entries' messages of `role`. */
const textsOf = (entries: Awaited<ReturnType<typeof agentSessionEntries>>, role: string) =>
  entries.filter((entry) => (entry.message as { role: string } | undefined)?.role === role).map((entry) => JSON.stringify((entry.message as { content: unknown }).content));

test(
  "a relay's closing the check refuses is corrected in the same session and recorded once",
  async () => {
    const { decisions, answerEntries, events, isSameThread } = (await threadRuns()).orchestrator;

    expect(textsOf(answerEntries, "toolResult").filter((text) => text.includes("summary must not be empty"))).toHaveLength(1);
    expect(events.filter((event) => event.kind === "contract")).toHaveLength(1);
    expect(decisions.map((fact) => fact.text).join("\n")).toContain("CORRECTED-DECISION");
    expect(isSameThread).toBe(true);
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "an orchestrator's thread that crosses the output limit is told once before its next request",
  async () => {
    const { answerEntries } = (await threadRuns()).orchestrator;

    const roles = answerEntries.map((entry) => (entry.message as { role: string } | undefined)?.role);
    const isNotice = (entry: (typeof answerEntries)[number]) => JSON.stringify(entry).includes("output tokens since your last result");
    const noticeIndex = answerEntries.findIndex(isNotice);
    expect(answerEntries.filter(isNotice)).toHaveLength(1);
    // After the crossing call's result, before those of the next call and the two closings.
    expect([roles.slice(0, noticeIndex).filter((role) => role === "toolResult").length, roles.slice(noticeIndex).filter((role) => role === "toolResult").length]).toEqual([1, 3]);
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a relay turn may end without a closing, also when a turn a dead launcher left still ran on the thread",
  async () => {
    const { isUnchangedRelayed, isRelayedPastLeftTurn, events } = (await threadRuns()).orchestrator;

    expect([isUnchangedRelayed, isRelayedPastLeftTurn]).toEqual([true, true]);
    expect(events.filter((event) => event.kind === "orchestrated")).toEqual([]);
  },
  ENGINE_TEST_TIMEOUT_MS,
);
