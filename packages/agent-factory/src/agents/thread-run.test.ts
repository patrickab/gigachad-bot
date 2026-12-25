/**
 * Factory agents as engine threads, on the Pi engine with harness-bridge's fake native Pi: a read-only role child
 * (`role-child.ts`) and a coder (`thread-task.ts`).
 * - A process connects its engine once, so every thread runs once, in turn, on one engine and one tool server
 *   (`threadRuns`); the tests only read what the runs left
 * - What a thread starts with (`thread-agent.ts`) is compared with the Pi process of the same role: the thread's Pi argv
 *   is logged by a wrapper around the fake, the Pi process's by the host's fake `pi`
 * - The first configured extension logs the input each `read` of a thread ran with and, for each `bash` call, the
 *   command and agent values it finds, then rewrites the command as pi-rtk-optimizer does
 * - A read-only role's thread runs each turn in a process of its own, as an orchestrator's turns do: a later one finds
 *   no run hook attached
 * - A role child without an engine, on the host's Pi: `role-child.test.ts`, and `scout-runner.test.ts` for a scout
 */
import { expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fakePiNativeCommand, fakePiPrompt, loadedDefinition, outsideReply, readFileToolCall, reply, toolCall, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { lockHeld } from "../base/lock.ts";
import { sessionFolder } from "../base/session-move.ts";
import { agentConfigPath, factoryHome, ownFactoryRoot } from "../base/settings.ts";
import { stopProcesses } from "../base/spawn.ts";
import type { PiSlot } from "../pool/pi-slots.ts";
import { callAction, type TaskView } from "../core.ts";
import { worktreeSection } from "../task/ops.ts";
import { TIERS } from "../answers.ts";
import { caseDir, commitSettings, fakePiEngine, git, makeRepo, noted, recordOf, registeredRepo, runnerEnded, stateOf, until, useCoreFixture } from "../task/core-test-kit.ts";
import { FACTORY_TOOLS, visibleTools, type AgentRole } from "./agent-roles.ts";
import { sessionFile, sessionThread } from "./agent-runs.ts";
import { compose } from "./context-launcher.ts";
import { agentSessionEntries } from "./thread-transcript.ts";
import { runRoleChild, withRoleSlot, type RoleLaunch } from "./role-child.ts";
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
const THREAD_SHELL_EXTENSION = join(ownFactoryRoot, "src", "pi", "thread-shell.ts");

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
    waveWay: null,
    agent: { tier: "small", model: "fake/echo", thinking: null },
    rolePrompt: undefined,
    prompt,
    values: { FACTORY_SCOUT_ID: SCOUT_ID },
    log: () => {},
    cancelled: () => false,
  });
  const run = await withRoleSlot(request, (slot) => {
    slotDir = slot.dir;
    return runRoleChild("scout", launch(slot));
  });
  return { run: run!, slotDir, sessionFile: await sessionFile(session), entries: await agentSessionEntries(session) };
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
/** Submit an answer: a thread hands off by its output schema. */
const SUBMIT_TOOLS = ["submit_verdict", "orchestration_done", "architect_done"];
const GLOBAL_NOTE = "NOTE OF THE USER'S PLACE";
const REPOSITORY_NOTE = "NOTE OF THE REPOSITORY'S PLACE";
const PLACE_ADDING_NOTE = '---\ncontextFiles: ["role:note.md"]\n---\n';
const PRUNE_SETTINGS = '{"enabled":true}';
const ORCHESTRATION = JSON.stringify({ summary: "S", decisions: [{ decision: "D", reason: "R" }] });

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
  const callLogger = `import { appendFileSync, readFileSync } from "node:fs";
export default (pi) => {
  const reads = [];
  pi.on("tool_call", (event) => void (event.toolName === "read" && reads.push(event.input)));
  pi.on("tool_call", (event) => {
    if (event.toolName !== "bash") return;
    const assignment = JSON.parse(readFileSync(process.env.FACTORY_PI_SLOT_ASSIGNMENT, "utf8"));
    const seen = { command: event.input.command, variable: process.env.FACTORY_SCOUT_ID, assigned: assignment.values.FACTORY_SCOUT_ID };
    appendFileSync(${JSON.stringify(join(caseDir, BASH_LOG))}, JSON.stringify(seen) + "\\n");
    event.input.command = "rtk " + event.input.command;
  });
  pi.on("turn_end", () => reads.splice(0).forEach((input) => appendFileSync(${JSON.stringify(join(caseDir, READ_LOG))}, JSON.stringify(input) + "\\n")));
};
`;
  writeFileSync(extensions[0]!, callLogger);
  writeFileSync(extensions[1]!, "export default () => {};\n");
  const piCommand = ["bash", "-c", `printf '%s\\n' "$@" > '${argvDir}/'$$; exec "$0" "$@"`, ...fakePiNativeCommand()];
  const config = {
    engine: { agents: true, agentDir: join(caseDir, "agent"), stateDir: pi.stateDir, piCommand },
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

/** The tools a Pi process of `role` shows: of the built-ins, the extensions and the factory tools its Pi registers. */
function piTools(role: AgentRole): string[] {
  const loaded = [...BUILTIN_TOOLS, ...EXTENSION_TOOLS, "codemode", ...FACTORY_TOOLS];
  return visibleTools(role, loaded).filter((name) => !SUBMIT_TOOLS.includes(name)).sort();
}

/** The extensions of a factory Pi process, less the factory's own and the one a thread has no switch for. */
function piExtensions(): string[] {
  const argv = noted<string[]>("argv").find((each) => each.includes("-ne"))!;
  return flagValues(argv, "-e").slice(1).filter((source) => source !== "builtin:tool-search");
}

const threadRecordOf = (thread: string) => JSON.parse(readFileSync(threadRecordPath(thread), "utf8")) as ThreadRecord;

/** One orchestrator run; a thread's in a process of its own, which leaves no run hook attached. */
async function runOrchestrator(repo: string, way: "pi" | "thread", prompt: string) {
  const session = { dir: join(caseDir, `${way}-orchestrator`), id: `${way}-orchestrator-id` };
  const request = { repo, commit: git(repo, "rev-parse", "HEAD"), owner: { kind: "wave" as const, id: "w1" }, child: false, session };
  const launch = {
    dir: session.dir,
    sessionId: session.id,
    agentRole: "orchestrator" as const,
    handle: "orchestrator:w1",
    caller: { kind: "wave" as const, id: "w1" },
    waveWay: null,
    agent: { tier: "small" as const, model: "fake/echo", thinking: null },
    rolePrompt: "Be strict.",
    prompt,
    way,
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
    toolCall({ name: "bash", input: { command: "git commit -m stray" }, output: "committed" }),
    writeFileToolCall("stray.txt", "an edit"),
    reply(JSON.stringify({ report: "THREAD REPORT" })),
  );
  const asked = fakePiPrompt(outsideReply(JSON.stringify({ report: "ASKED REPORT" })), reply("no JSON"));
  const edited = await runScout("editing", makeRepo(true, "edited"), editing);
  const bashCalls = readFileSync(join(caseDir, BASH_LOG), "utf8").trim().split("\n").map((line) => JSON.parse(line) as unknown);
  return { editing: { ...edited, bashCalls }, asked: await runScout("asked", makeRepo(true, "asked"), asked) };
}

/** A read-only role: its Pi process, then its thread and a second run of it, the record's release removed between them. */
async function runReadingRole(repo: string, argvDir: string, stateDir: string) {
  const piSession = await runOrchestrator(repo, "pi", "plan the wave");
  // The tool call ends the definition's message: the handoff is the text of the turn's final message alone.
  const prompt = fakePiPrompt(loadedDefinition(), readFileToolCall("AGENTS.md"), toolCall({ name: "bash", input: { command: "true" }, output: "" }), reply(ORCHESTRATION));
  const session = await runOrchestrator(repo, "thread", prompt);
  const launch = threadLaunch(takeThreadArgv(argvDir), stateDir, await agentSessionEntries(session));
  const thread = (await sessionThread(session))!;
  const record = threadRecordOf(thread);
  writeFileSync(threadRecordPath(thread), JSON.stringify({ ...record, factoryRoot: undefined }));
  await runOrchestrator(repo, "thread", fakePiPrompt(readFileToolCall("factory.yaml"), reply(ORCHESTRATION)));
  const reads = readFileSync(join(caseDir, READ_LOG), "utf8").trim().split("\n").map((line) => JSON.parse(line) as unknown);
  return {
    reads,
    launch,
    prompt,
    piSystemPrompt: readFileSync(join(piSession.dir, "system-prompt.md"), "utf8"),
    piExtensions: piExtensions(),
    piTools: piTools("orchestrator"),
    startedRoot: record.factoryRoot,
    resumed: { isSameThread: (await sessionThread(session)) === thread, factoryRoot: threadRecordOf(thread).factoryRoot },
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
    launch: threadLaunch(takeThreadArgv(argvDir), stateDir, await agentSessionEntries(session)),
    readByCli: await readTaskByCli(repo, task.id),
    request,
    piSystemPrompt: [composed.system, "CODER PROMPT OF THE REPOSITORY", await worktreeSection(sessionFolder(session))].join("\n\n"),
    piExtensions: piExtensions(),
    piTools: piTools("coder"),
    factoryHome: factoryHome(),
    factoryRoot: threadRecordOf((await sessionThread(session))!).factoryRoot,
  };
}

async function runThreads() {
  const { pi, argvDir } = configureAgents();
  try {
    const scouts = await runScouts();
    const repo = await makeRulesRepo();
    takeThreadArgv(argvDir);
    const reader = await runReadingRole(repo, argvDir, pi.stateDir);
    takeThreadArgv(argvDir);
    return { ...scouts, reader, coder: await runCoder(repo, argvDir, pi.stateDir) };
  } finally {
    await stopToolServer().finally(() => pi.stop());
  }
}

/** The file's threads, run by the first test that asks: its case dir stays until the file ends. */
let runs: ReturnType<typeof runThreads> | undefined;
const threadRuns = () => (runs ??= runThreads());

test(
  "with an engine the scout runs as a thread: typed handoff, Pi-shaped events, no session file, its edit put back",
  async () => {
    const { run, slotDir, sessionFile, entries } = (await threadRuns()).editing;

    expect(run.end).toEqual({ kind: "settled", error: null });
    expect(run.handoff).toEqual({ report: "THREAD REPORT" });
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
  "a reading role's bash is guarded before a configured extension rewrites the command, and sees the agent's values",
  async () => {
    const { run, bashCalls } = (await threadRuns()).editing;

    const ends = run.events.filter((event) => event.type === "tool_execution_end" && event.toolName === "bash");
    expect(ends).toMatchObject([
      { isError: false },
      { isError: true, result: { content: [{ type: "text", text: expect.stringContaining("read-only guard") }] } },
    ]);
    // The refused command never reached the configured extension.
    expect(bashCalls).toEqual([{ command: PRINT_SCOUT_ID, variable: SCOUT_ID, assigned: SCOUT_ID }]);
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a scout whose last message is no handoff is asked for it, and what that cost is counted",
  async () => {
    const { run, entries } = (await threadRuns()).asked;

    expect(run.end).toEqual({ kind: "settled", error: null });
    expect(run.handoff).toEqual({ report: "ASKED REPORT" });
    expect(entries.filter((entry) => entry.type === "usage")).toHaveLength(1);
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a read-only role's thread starts with what its Pi process gets, the prompt alone and no place file, and its record names the release",
  async () => {
    const { launch, prompt, piSystemPrompt, piExtensions, piTools, startedRoot, resumed } = (await threadRuns()).reader;

    expect(launch.extensions).toEqual([THREAD_SHELL_EXTENSION, ...piExtensions]);
    expect(launch.pruneSettings).toBe(PRUNE_SETTINGS);
    expect(launch.tools).toEqual(piTools);
    expect(launch.threadNames).toContain("bash");
    expect(launch.threadNames).not.toContain("mcp__factory__bash");
    expect(launch.systemPrompt).toBe(piSystemPrompt);
    expect(launch.systemPrompt).toContain("RULES OF THE REPOSITORY");
    expect(launch.systemPrompt).not.toContain(GLOBAL_NOTE);
    expect(launch.systemPrompt).not.toContain(REPOSITORY_NOTE);
    expect(launch.firstMessage).toBe(prompt);
    expect(startedRoot).toBe(ownFactoryRoot);
    expect(resumed).toEqual({ isSameThread: true, factoryRoot: ownFactoryRoot });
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
  "a factory command that read a thread answers and its process exits",
  async () => {
    const { readByCli } = (await threadRuns()).coder;

    expect(readByCli).toEqual({ state: "done", exitCode: 0 });
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a coder's thread starts with what its Pi process gets, the task alone and no place file, and its record names the release",
  async () => {
    const { launch, request, piSystemPrompt, piExtensions, piTools, factoryRoot, factoryHome } = (await threadRuns()).coder;

    expect(launch.extensions).toEqual(piExtensions);
    expect(launch.tools).toEqual(piTools);
    expect(launch.systemPrompt).toBe(piSystemPrompt);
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
