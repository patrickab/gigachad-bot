// Describes how to start the Pi process of one session: command, arguments, environment and working directory.
// A session with an agent definition loads exactly that definition, one without loads what a terminal Pi loads.
// Shell commands get no secret-like or unlisted environment variable unless the definition switches that off.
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
import { readFileUnlessMissing } from "../files";
import { isHandedOn } from "../handedOnEnvironment";
import { WITHHELD_NAMES_VARIABLE } from "./shellDescriptionExtension";
import { ALSO_TOOLS_VARIABLE } from "./toolHookExtension";
import type { ToolGate } from "./wire/operations";
import { errorText } from "../values";

const execFileAsync = promisify(execFile);

// Only these files are copied, so each may import packages but no file of this project.
const ENGINE_EXTENSION_FILES = {
  engine: "piExtension.ts",
  shellDescription: "shellDescriptionExtension.ts",
  toolHook: "toolHookExtension.ts",
};

const BARE_PI_FLAGS = ["--no-skills", "--no-prompt-templates", "--no-context-files", "--no-themes", "--no-approve"];
// Pi substitutes its default prompt for an empty system prompt.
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
// Matches no tool, but makes Pi's allowlist filter MCP tools too, also those called from codemode.
const MCP_FILTER_ENTRY = "mcp__";
// Pi session ids are UUIDs; anything else must not become a path segment of `stateDir`.
const SAFE_SESSION_ID_PATTERN = /^[A-Za-z0-9_-]+$/;

export type PiLaunchInput = {
  sessionId: SessionId;
  /** Absolute path of the session file, existing or not. */
  sessionFile: string;
  workspace: string;
  /** Whether Pi and its children see `workspace` read-only. Default: false. */
  isReadOnly?: boolean;
  /** `<provider>/<id>`; `undefined` leaves the model to Pi (the session file's, else the default). */
  model?: ModelId;
  /** `undefined` or `null` leaves the level to Pi. */
  thinking?: ThinkingLevel | null;
  /** `undefined` for a session never given an agent definition. */
  setup?: AgentDefinition;
  userAgentDir: string;
  stateDir: string;
  /** The command that runs Pi, without Pi's own arguments. */
  piCommand: string[];
  /** Absolute paths, loaded in addition to the definition's extensions. */
  extensions: string[];
  /** Like `extensions`, but loaded before the definition's, so that their tools win over those of the same name. */
  leadingExtensions?: string[];
  /** `undefined` for a session created without `beforeTool`. */
  toolGate?: ToolGate;
  /** Answers a server with `signIn` as the session reaches it. */
  connectSignedInServer: (server: McpServer) => Promise<McpServer>;
};

export type PiLaunch = {
  command: string;
  args: string[];
  env: Record<string, string>;
  cwd: string;
  /** The systemd slice of the process's scope; `undefined`: the starter's. */
  slice?: string;
};

/** Where the running service keeps its copies of the engine's extensions. */
export function engineExtensionPaths(stateDir: string): Record<keyof typeof ENGINE_EXTENSION_FILES, string> {
  const directory = join(stateDir, "extensions");
  return {
    engine: join(directory, ENGINE_EXTENSION_FILES.engine),
    shellDescription: join(directory, ENGINE_EXTENSION_FILES.shellDescription),
    toolHook: join(directory, ENGINE_EXTENSION_FILES.toolHook),
  };
}

/** Copies the engine's extensions into `stateDir`; only the service holding its socket may, once, as it starts. */
// Copies, because a deploy changes the sources under a running service, which newer extensions may not match.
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

/** With a setup it rebuilds the session's launch files, so no Pi process of the session may be running. */
export async function buildPiLaunch(input: PiLaunchInput): Promise<PiLaunch> {
  const [command, ...commandArguments] = input.piCommand;
  if (command === undefined) throw new EngineError("invalid_input", "The Pi command is empty");
  // No `--session-dir`: Pi would write session files flat into it.
  const sessionArguments = ["--mode", "rpc", "--session", input.sessionFile];
  const setup =
    input.setup === undefined
      ? { args: ["--agent-dir", input.userAgentDir], slice: undefined, withholdsSecrets: true }
      : await preparedSetup(input, input.setup);
  const gateExtensions = input.toolGate === undefined ? [] : [engineExtensionPaths(input.stateDir).toolHook];
  // An inherited list would withhold from a session that switched withholding off.
  const { [WITHHELD_NAMES_VARIABLE]: _inherited, ...environment } = definedValues(process.env);
  const gateEnvironment: Record<string, string> =
    input.toolGate === undefined ? {} : { [ALSO_TOOLS_VARIABLE]: JSON.stringify(input.toolGate.alsoTools) };
  const env = { ...environment, ...gateEnvironment };
  const launch: PiLaunch = {
    command,
    args: [
      ...commandArguments,
      ...sessionArguments,
      ...modelArguments(input),
      ...extensionArguments(input.leadingExtensions ?? []),
      ...setup.args,
      ...extensionArguments([...input.extensions, ...gateExtensions]),
    ],
    env: setup.withholdsSecrets ? withWithheldNames(env) : env,
    cwd: input.workspace,
    slice: setup.slice,
  };
  return input.isReadOnly === true ? withReadOnlyWorkspace(launch) : launch;
}

function extensionArguments(extensions: string[]): string[] {
  return extensions.flatMap((extension) => ["--extension", extension]);
}

/** `environment` plus the list of its variables that the session's shell commands must not find. */
function withWithheldNames(environment: Record<string, string>): Record<string, string> {
  const withheldNames = Object.keys(environment).filter((name) => !isHandedOn(name));
  return { ...environment, [WITHHELD_NAMES_VARIABLE]: JSON.stringify(withheldNames) };
}

/** `launch` with its `cwd` mounted read-only; rejects `unavailable` when bubblewrap cannot do that here. */
// bwrap stays in Pi's process group and ignores its SIGTERM: dying of it would pass for Pi's exit.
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
    throw new EngineError("unavailable", `A read-only session needs a working bubblewrap (bwrap) on this machine: ${errorText(error)}`);
  }
}

function modelArguments({ model, thinking }: PiLaunchInput): string[] {
  const thinkingArguments = thinking === undefined || thinking === null ? [] : ["--thinking", thinking];
  if (model === undefined) return thinkingArguments;
  const { provider, modelId } = providerAndModelId(model);
  return ["--provider", provider, "--model", modelId, ...thinkingArguments];
}

/** The two parts of a `<provider>/<id>` model id; rejects `invalid_input` without a provider. */
export function providerAndModelId(model: ModelId): { provider: string; modelId: string } {
  const separatorIndex = model.indexOf("/");
  if (separatorIndex <= 0) throw new EngineError("invalid_input", `A Pi model id is <provider>/<id>, got ${model}`);
  return { provider: model.slice(0, separatorIndex), modelId: model.slice(separatorIndex + 1) };
}

/** Builds the session's launch files and answers what of `setup` the launch passes on. */
async function preparedSetup(
  input: PiLaunchInput,
  setup: AgentDefinition,
): Promise<{ args: string[]; slice?: string; withholdsSecrets: boolean }> {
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
    ...extensionArguments(definitionExtensions(definition)),
    ...toolArguments(definition),
  ];
  return { args, slice: definition.slice, withholdsSecrets: definition.withholdsSecrets };
}

function reachableServers(servers: McpServer[], { connectSignedInServer }: PiLaunchInput): Promise<McpServer[]> {
  return Promise.all(servers.map((server) => (server.signIn === undefined ? server : connectSignedInServer(server))));
}

function hasOnDemandServer(definition: ResolvedPiDefinition): boolean {
  return definition.mcpServers.some((server) => server.isOnDemand === true);
}

function definitionExtensions(definition: ResolvedPiDefinition): string[] {
  // `--no-extensions` drops Pi's built-in ones, so each needed one is named.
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
  // Added under `only` too: without it the on-demand tools the limit allows could not be found.
  const toolSearch = hasOnDemandServer(definition) ? [PI_TOOL_SEARCH_TOOL] : [];
  const { toolLimit } = definition;
  if (toolLimit !== undefined && "only" in toolLimit) {
    return ["--no-builtin-tools", "--tools", toolAllowlist([...toolLimit.only, ...toolSearch], selectedTools)];
  }
  // `+name` picks built-ins without dropping extension or MCP tools.
  const addedTools = [...selectedTools, ...toolSearch].map((tool) => `+${tool}`);
  const toolSelection = addedTools.length === 0 ? [] : ["--tools", addedTools.join(",")];
  const excludedTools = toolLimit === undefined ? [] : toolLimit.except.filter(isToolName);
  const toolExclusion = excludedTools.length === 0 ? [] : ["--exclude-tools", excludedTools.join(",")];
  return ["--no-builtin-tools", ...toolSelection, ...toolExclusion];
}

// Naming a built-in tool the definition leaves out would turn it on.
function toolAllowlist(only: string[], selectedTools: string[]): string {
  const isWithinSelection = (name: string) => !PI_BUILTIN_TOOL_NAMES.has(name) || selectedTools.includes(name);
  return [...only.filter(isToolName).filter(isWithinSelection), MCP_FILTER_ENTRY].join(",");
}

/** Pi reads `*` as a pattern, `,` as a separator and a leading `+` or `-` as a modifier; no tool name holds any. */
function isToolName(name: string): boolean {
  return !name.includes("*") && !name.includes(",") && !/^[+-]/.test(name);
}

export function definedValues(environment: Record<string, string | undefined>): Record<string, string> {
  const definedEntries = Object.entries(environment).filter((entry): entry is [string, string] => entry[1] !== undefined);
  return Object.fromEntries(definedEntries);
}
