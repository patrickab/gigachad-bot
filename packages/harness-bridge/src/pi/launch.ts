// Describes how to start the Pi process of one session: command, argv, environment and working directory.
// - With a setup (the session's stored agent definition): a bare launch, so Pi loads exactly the definition
//   and none of the user's resources: `--agent-dir` the session's own agent dir (`agentDir.ts`), the bare flags,
//   `--system-prompt` a file holding the prompt and its context file blocks, one `--skill` per skill, the definition's
//   extensions (plus `builtin:mcp` with MCP servers, since `--no-extensions` drops it), the tools as `--tools +a,+b`
//   after `--no-builtin-tools` (`+` picks built-ins without dropping extension or MCP tools), `--no-tools` without
//   any tool source
// - A definition's `toolLimit`: `except` as `--exclude-tools`, which Pi applies to every tool. `only` as a plain
//   `--tools a,b` allowlist instead of the `+` form, with an `mcp__` entry, without which Pi keeps unlisted MCP tools
//   callable from codemode
// - With an `isOnDemand` MCP server: also `--extension builtin:tool-search` and `tool_search` among the selected tools,
//   also under a `toolLimit.only` that does not name it: without it the tools the limit allows could not be found
// - A server with `signIn` goes into the session's `mcp.json` as `connectSignedInServer` answers it, never with its own
//   connection; the stored definition stays without a login
// - With `extras.codemode`: also `--extension builtin:codemode` and `+codemode` in the one `--tools` list (so never
//   `--no-tools`); without it neither appears, so nothing can activate codemode
// - Without a setup (a session started in the terminal): what a terminal Pi loads, the user's agent dir and no
//   definition flags
// - Always `--mode rpc`, `--session <file>`, the caller's extensions last, never `--session-dir` (Pi would write
//   session files flat into it)
// - A gated session (`toolGate`, from `beforeTool`) also loads the tool hook extension (`toolHookExtension.ts`) after
//   the caller's, its `alsoTools` in the environment; an ungated one never loads it
// - The engine's own extensions load from `<stateDir>/extensions/`, copied there when the service starts
//   (`copyEngineExtensions`). Trap: a deploy changes the source files under a running service, and a session loading
//   the changed ones may wait forever for an answer the older service does not know
// - Every call with a setup re-resolves the definition (so changed context files, extensions, settings and tools reach
//   old sessions) and rebuilds `<stateDir>/launch/<sessionId>/`; it rejects what `definition.ts` rejects. Call it only
//   while no Pi process of the session runs
// - A read-only session (`isReadOnly`): the same launch run by `bwrap`, which mounts the workspace read-only for Pi and
//   all its children and leaves every other path as it is. The mount is tried first, so a missing or broken bubblewrap
//   rejects `unavailable` by name; bwrap itself runs nothing when it cannot mount, so Pi never runs writable
// - Trap: bwrap stays as Pi's parent, in Pi's process group, and would die of the group's SIGTERM at once, passing for
//   Pi's exit while Pi still shuts down. So bwrap ignores SIGTERM (`env --ignore-signal`), Pi does not, and bwrap exits
//   with Pi
// - A definition's `PiExtras.slice` is handed on as the launch's, for `piProcess.ts` to place the process in
// - It starts no Pi: the caller spawns the returned description
// Works with `definition.ts` (resolving the setup) and `agentDir.ts` (the session's agent dir).
import { execFile } from "node:child_process";
import { copyFile, mkdir, realpath, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

import {
  EngineError,
  type AgentDefinition,
  type McpServer,
  type ModelId,
  type SessionId,
  type ThinkingLevel,
} from "harness-bridge";

import { buildSessionAgentDir } from "./agentDir";
import { resolvePiDefinition, type ResolvedPiDefinition } from "./definition";
import { readFileUnlessMissing } from "./files";
import { ALSO_TOOLS_VARIABLE } from "./toolHookExtension";
import type { ToolGate } from "./wire/operations";

const execFileAsync = promisify(execFile);

/** Each must stay a single file: only it is copied, so it may import packages but no file of this project. */
const ENGINE_EXTENSION_FILES = {
  engine: "piExtension.ts",
  shellDescription: "shellDescriptionExtension.ts",
  toolHook: "toolHookExtension.ts",
};

/** Pi drops its own resources with these, so a session loads only its definition. */
const BARE_PI_FLAGS = ["--no-skills", "--no-prompt-templates", "--no-context-files", "--no-themes", "--no-approve"];
/** Pi substitutes its default prompt for an empty system prompt. */
const EMPTY_SYSTEM_PROMPT = " ";
const PI_MCP_EXTENSION = "builtin:mcp";
const PI_CODEMODE_EXTENSION = "builtin:codemode";
const PI_CODEMODE_TOOL = "codemode";
const PI_TOOL_SEARCH_EXTENSION = "builtin:tool-search";
const PI_TOOL_SEARCH_TOOL = "tool_search";
const PI_BUILTIN_TOOL_NAMES: ReadonlySet<string> = new Set([
  "read",
  "bash",
  "powershell",
  "edit",
  "write",
  "grep",
  "find",
  "ls",
]);
/** Matches no tool, but makes Pi's allowlist filter MCP tools too. */
const MCP_FILTER_ENTRY = "mcp__";
/** Pi session ids are UUIDs; anything else must not become a path segment of `stateDir`. */
const SAFE_SESSION_ID_PATTERN = /^[A-Za-z0-9_-]+$/;

export type PiLaunchInput = {
  sessionId: SessionId;
  /** Absolute path of the session file, existing or not. */
  sessionFile: string;
  /** The session's working directory: its header's `cwd`. */
  workspace: string;
  /** Whether Pi and its children see `workspace` read-only. Default: false. */
  isReadOnly?: boolean;
  /** `<provider>/<id>`; `undefined` leaves the model to Pi (the session file's, else the default). */
  model?: ModelId;
  /** `undefined` or `null` leaves the level to Pi. */
  thinking?: ThinkingLevel | null;
  /** The session's stored agent definition; `undefined` for a session never given one. */
  setup?: AgentDefinition;
  userAgentDir: string;
  stateDir: string;
  /** The command that runs Pi, without Pi's own arguments. */
  piCommand: string[];
  /** Extensions the caller loads in addition to the definition's (the engine's own), absolute paths. */
  extensions: string[];
  /** The session's tool gate; `undefined` for a session created without `beforeTool`. */
  toolGate?: ToolGate;
  /** Answers a server with `signIn` as the session reaches it with its login; required once the setup has one. */
  connectSignedInServer?: (server: McpServer) => Promise<McpServer>;
  /** Default: this process's environment. */
  environment?: Record<string, string | undefined>;
};

export type PiLaunch = {
  command: string;
  args: string[];
  env: Record<string, string>;
  cwd: string;
  /** The systemd slice of the process's scope; `undefined`: the starter's. */
  slice?: string;
};

/** The running service's own copies of the engine's extensions. */
export function engineExtensionPaths(stateDir: string): Record<keyof typeof ENGINE_EXTENSION_FILES, string> {
  const directory = join(stateDir, "extensions");
  return {
    engine: join(directory, ENGINE_EXTENSION_FILES.engine),
    shellDescription: join(directory, ENGINE_EXTENSION_FILES.shellDescription),
    toolHook: join(directory, ENGINE_EXTENSION_FILES.toolHook),
  };
}

/** Copies the engine's extensions into `stateDir`; only the service holding its socket may, once, as it starts. */
export async function copyEngineExtensions(stateDir: string): Promise<void> {
  const copies = engineExtensionPaths(stateDir);
  await mkdir(dirname(copies.engine), { recursive: true });
  await copyFile(sourceFile(ENGINE_EXTENSION_FILES.engine), copies.engine);
  await copyFile(sourceFile(ENGINE_EXTENSION_FILES.shellDescription), copies.shellDescription);
  await copyFile(sourceFile(ENGINE_EXTENSION_FILES.toolHook), copies.toolHook);
}

function sourceFile(name: string): string {
  return fileURLToPath(new URL(name, import.meta.url));
}

/** Where a session with a setup keeps its launch files below `stateDir`. */
export function sessionLaunchPaths(stateDir: string, sessionId: SessionId): { agentDir: string; systemPromptFile: string } {
  if (!SAFE_SESSION_ID_PATTERN.test(sessionId)) {
    throw new EngineError("invalid_input", `The session id ${JSON.stringify(sessionId)} cannot name a launch directory`);
  }
  const directory = join(stateDir, "launch", sessionId);
  return { agentDir: join(directory, "agent"), systemPromptFile: join(directory, "system-prompt.md") };
}

/** Whether the session's last launch with a setup passed Pi exactly `systemPrompt`, context file texts included. */
export async function isLaunchedSystemPrompt(stateDir: string, sessionId: SessionId, systemPrompt: string): Promise<boolean> {
  const launched = await readFileUnlessMissing(sessionLaunchPaths(stateDir, sessionId).systemPromptFile);
  return launched === systemPromptFileContent(systemPrompt);
}

function systemPromptFileContent(systemPrompt: string): string {
  return systemPrompt === "" ? EMPTY_SYSTEM_PROMPT : systemPrompt;
}

/** The launch of the session's Pi process; with a setup it first rebuilds the session's launch files. */
export async function buildPiLaunch(input: PiLaunchInput): Promise<PiLaunch> {
  const [command, ...commandArguments] = input.piCommand;
  if (command === undefined) throw new EngineError("invalid_input", "The Pi command is empty");
  const sessionArguments = ["--mode", "rpc", "--session", input.sessionFile];
  const setup =
    input.setup === undefined
      ? { args: ["--agent-dir", input.userAgentDir], slice: undefined }
      : await preparedSetup(input, input.setup);
  const gateExtensions = input.toolGate === undefined ? [] : [engineExtensionPaths(input.stateDir).toolHook];
  const extensionArguments = [...input.extensions, ...gateExtensions].flatMap((extension) => ["--extension", extension]);
  const environment = definedValues(input.environment ?? process.env);
  const gateEnvironment: Record<string, string> =
    input.toolGate === undefined ? {} : { [ALSO_TOOLS_VARIABLE]: JSON.stringify(input.toolGate.alsoTools) };
  const launch: PiLaunch = {
    command,
    args: [...commandArguments, ...sessionArguments, ...modelArguments(input), ...setup.args, ...extensionArguments],
    env: { ...environment, ...gateEnvironment },
    cwd: input.workspace,
    slice: setup.slice,
  };
  return input.isReadOnly === true ? withReadOnlyWorkspace(launch) : launch;
}

/** `launch` with its `cwd` mounted read-only; rejects `unavailable` when bubblewrap cannot do that here. */
async function withReadOnlyWorkspace(launch: PiLaunch): Promise<PiLaunch> {
  // bwrap cannot mount onto a path that leads through a symlink.
  const workspace = await realpath(launch.cwd);
  const readOnlyMount = ["--unshare-user", "--dev-bind", "/", "/", "--ro-bind", workspace, workspace, "--chdir", workspace];
  const inReadOnlyMount = (command: string, args: string[]): PiLaunch => ({
    ...launch,
    command: "env",
    args: ["--ignore-signal=TERM", "bwrap", ...readOnlyMount, "--", "env", "--default-signal=TERM", command, ...args],
  });
  await requireStartable(inReadOnlyMount("true", []));
  return inReadOnlyMount(launch.command, launch.args);
}

async function requireStartable({ command, args, env, cwd }: PiLaunch): Promise<void> {
  try {
    await execFileAsync(command, args, { env, cwd });
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    throw new EngineError("unavailable", `A read-only session needs a working bubblewrap (bwrap) on this machine: ${reason}`);
  }
}

function modelArguments({ model, thinking }: PiLaunchInput): string[] {
  const thinkingArguments = thinking === undefined || thinking === null ? [] : ["--thinking", thinking];
  if (model === undefined) return thinkingArguments;
  const separatorIndex = model.indexOf("/");
  if (separatorIndex <= 0) throw new EngineError("invalid_input", `A Pi model id is <provider>/<id>, got ${model}`);
  const provider = model.slice(0, separatorIndex);
  const modelId = model.slice(separatorIndex + 1);
  return ["--provider", provider, "--model", modelId, ...thinkingArguments];
}

/** Builds the session's launch files and answers what of `setup` the launch passes on. */
async function preparedSetup(input: PiLaunchInput, setup: AgentDefinition): Promise<{ args: string[]; slice?: string }> {
  const resolved = await resolvePiDefinition(setup);
  const definition = { ...resolved, mcpServers: await reachableServers(resolved.mcpServers, input) };
  const paths = sessionLaunchPaths(input.stateDir, input.sessionId);
  await buildSessionAgentDir(paths.agentDir, input.userAgentDir, definition);
  await mkdir(dirname(paths.systemPromptFile), { recursive: true });
  // A file, because Pi would read prompt text that happens to name an existing file.
  await writeFile(paths.systemPromptFile, systemPromptFileContent(definition.systemPrompt));
  const args = [
    "--agent-dir",
    paths.agentDir,
    ...BARE_PI_FLAGS,
    "--system-prompt",
    paths.systemPromptFile,
    // Any explicit append, even empty, keeps the agent dir's APPEND_SYSTEM.md out.
    "--append-system-prompt",
    "",
    "--no-extensions",
    ...definition.skills.flatMap((skill) => ["--skill", skill]),
    ...definitionExtensions(definition).flatMap((extension) => ["--extension", extension]),
    ...toolArguments(definition),
  ];
  return { args, slice: definition.slice };
}

function reachableServers(servers: McpServer[], { connectSignedInServer }: PiLaunchInput): Promise<McpServer[]> {
  const reachableServer = async (server: McpServer) => {
    if (server.signIn === undefined) return server;
    if (connectSignedInServer === undefined) {
      throw new EngineError("invalid_input", `The MCP server "${server.name}" has a sign-in, but the launch got no way to its login`);
    }
    return connectSignedInServer(server);
  };
  return Promise.all(servers.map(reachableServer));
}

function hasOnDemandServer(definition: ResolvedPiDefinition): boolean {
  return definition.mcpServers.some((server) => server.isOnDemand === true);
}

function definitionExtensions(definition: ResolvedPiDefinition): string[] {
  const hasMcpServers = definition.mcpServers.length > 0;
  const codemodeExtensions = definition.isCodemodeEnabled ? [PI_CODEMODE_EXTENSION] : [];
  const toolSearchExtensions = hasOnDemandServer(definition) ? [PI_TOOL_SEARCH_EXTENSION] : [];
  return [
    ...definition.extensions,
    ...(hasMcpServers ? [PI_MCP_EXTENSION] : []),
    ...toolSearchExtensions,
    ...codemodeExtensions,
  ];
}

function toolArguments(definition: ResolvedPiDefinition): string[] {
  const hasToolSources =
    definition.tools.length > 0 ||
    definition.extensions.length > 0 ||
    definition.mcpServers.length > 0 ||
    definition.isCodemodeEnabled;
  if (!hasToolSources) return ["--no-tools"];
  const selectedTools = [...definition.tools, ...(definition.isCodemodeEnabled ? [PI_CODEMODE_TOOL] : [])];
  const toolSearch = hasOnDemandServer(definition) ? [PI_TOOL_SEARCH_TOOL] : [];
  const { toolLimit } = definition;
  if (toolLimit !== undefined && "only" in toolLimit) {
    return ["--no-builtin-tools", "--tools", toolAllowlist([...toolLimit.only, ...toolSearch], selectedTools)];
  }
  const addedTools = [...selectedTools, ...toolSearch].map((tool) => `+${tool}`);
  const toolSelection = addedTools.length === 0 ? [] : ["--tools", addedTools.join(",")];
  const excludedTools = toolLimit === undefined ? [] : toolLimit.except.filter(isToolName);
  const toolExclusion = excludedTools.length === 0 ? [] : ["--exclude-tools", excludedTools.join(",")];
  return ["--no-builtin-tools", ...toolSelection, ...toolExclusion];
}

/** The `--tools` allowlist of `only`: naming a built-in tool the definition leaves out would turn it on. */
function toolAllowlist(only: string[], selectedTools: string[]): string {
  const isWithinSelection = (name: string) => !PI_BUILTIN_TOOL_NAMES.has(name) || selectedTools.includes(name);
  return [...only.filter(isToolName).filter(isWithinSelection), MCP_FILTER_ENTRY].join(",");
}

/** Pi reads `*` as a pattern, `,` as a separator and a leading `+` or `-` as a modifier; no tool name holds any. */
function isToolName(name: string): boolean {
  return !name.includes("*") && !name.includes(",") && !/^[+-]/.test(name);
}

/** The environment without its unset variables, as a Pi process takes it. */
export function definedValues(environment: Record<string, string | undefined>): Record<string, string> {
  const definedEntries = Object.entries(environment).filter((entry): entry is [string, string] => entry[1] !== undefined);
  return Object.fromEntries(definedEntries);
}
