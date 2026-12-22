// Describes how to start the Pi process of one session: command, argv, environment and working directory.
// - With a setup (the session's stored agent definition): the fork's bare launch, so Pi loads exactly the definition
//   and none of the user's resources: `--agent-dir` the session's own agent dir (`agentDir.ts`), the bare flags,
//   `--system-prompt` a file holding the prompt and its context file blocks, one `--skill` per skill, the definition's
//   extensions (plus `builtin:mcp` with MCP servers, since `--no-extensions` drops it), the tools as `--tools +a,+b`
//   after `--no-builtin-tools` (`+` picks built-ins without dropping extension or MCP tools), `--no-tools` without
//   any tool source
// - With `extras.codemode`: also `--extension builtin:codemode` and `+codemode` in the one `--tools` list (so never
//   `--no-tools`); without it neither appears, so nothing can activate codemode
// - Without a setup (a session started in the terminal): what a terminal Pi loads, the user's agent dir and no
//   definition flags
// - Always `--mode rpc`, `--session <file>`, the caller's extensions last, never `--session-dir` (Pi would write
//   session files flat into it)
// - A gated session (`toolGate`, from `beforeTool`) also loads the tool hook extension (`toolHookExtension.ts`) after
//   the caller's, its `alsoTools` in the environment; an ungated one never loads it
// - Every call with a setup re-resolves the definition (so changed context files, extensions, settings and tools reach
//   old sessions) and rebuilds `<stateDir>/launch/<sessionId>/`; it rejects what `definition.ts` rejects. Call it only
//   while no Pi process of the session runs
// - It starts nothing: the caller spawns the returned description
// Works with `definition.ts` (resolving the setup) and `agentDir.ts` (the session's agent dir).
import { mkdir, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { EngineError, type AgentDefinition, type ModelId, type SessionId, type ThinkingLevel } from "harness-bridge";

import { buildSessionAgentDir } from "./agentDir";
import { resolvePiDefinition, type ResolvedPiDefinition } from "./definition";
import { ALSO_TOOLS_VARIABLE } from "./toolHookExtension";

const TOOL_HOOK_EXTENSION = fileURLToPath(new URL("./toolHookExtension.ts", import.meta.url));

/** Pi drops its own resources with these, so a session loads only its definition. */
const BARE_PI_FLAGS = ["--no-skills", "--no-prompt-templates", "--no-context-files", "--no-themes", "--no-approve"];
/** Pi substitutes its default prompt for an empty system prompt. */
const EMPTY_SYSTEM_PROMPT = " ";
const PI_MCP_EXTENSION = "builtin:mcp";
const PI_CODEMODE_EXTENSION = "builtin:codemode";
const PI_CODEMODE_TOOL = "codemode";
/** Pi session ids are UUIDs; anything else must not become a path segment of `stateDir`. */
const SAFE_SESSION_ID_PATTERN = /^[A-Za-z0-9_-]+$/;

export type PiLaunchInput = {
  sessionId: SessionId;
  /** Absolute path of the session file, existing or not. */
  sessionFile: string;
  /** The session's working directory: its header's `cwd`. */
  workspace: string;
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
  /** Default: this process's environment. */
  environment?: Record<string, string | undefined>;
};

/** How a session created with `beforeTool` is gated: `alsoTools` as `RunHooks.beforeTool` gave it. */
export type ToolGate = { alsoTools: string[] };

export type PiLaunch = { command: string; args: string[]; env: Record<string, string>; cwd: string };

/** Where a session with a setup keeps its launch files below `stateDir`. */
export function sessionLaunchPaths(stateDir: string, sessionId: SessionId): { agentDir: string; systemPromptFile: string } {
  if (!SAFE_SESSION_ID_PATTERN.test(sessionId)) {
    throw new EngineError("invalid_input", `The session id ${JSON.stringify(sessionId)} cannot name a launch directory`);
  }
  const directory = join(stateDir, "launch", sessionId);
  return { agentDir: join(directory, "agent"), systemPromptFile: join(directory, "system-prompt.md") };
}

/** The launch of the session's Pi process; with a setup it first rebuilds the session's launch files. */
export async function buildPiLaunch(input: PiLaunchInput): Promise<PiLaunch> {
  const [command, ...commandArguments] = input.piCommand;
  if (command === undefined) throw new EngineError("invalid_input", "The Pi command is empty");
  const sessionArguments = ["--mode", "rpc", "--session", input.sessionFile];
  const setupArguments =
    input.setup === undefined ? ["--agent-dir", input.userAgentDir] : await preparedSetupArguments(input, input.setup);
  const gateExtensions = input.toolGate === undefined ? [] : [TOOL_HOOK_EXTENSION];
  const extensionArguments = [...input.extensions, ...gateExtensions].flatMap((extension) => ["--extension", extension]);
  const environment = definedValues(input.environment ?? process.env);
  const gateEnvironment: Record<string, string> =
    input.toolGate === undefined ? {} : { [ALSO_TOOLS_VARIABLE]: JSON.stringify(input.toolGate.alsoTools) };
  return {
    command,
    args: [...commandArguments, ...sessionArguments, ...modelArguments(input), ...setupArguments, ...extensionArguments],
    env: { ...environment, ...gateEnvironment },
    cwd: input.workspace,
  };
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

/** Rebuilds the session's agent dir and system prompt file from `setup`; the arguments that load exactly it. */
async function preparedSetupArguments(input: PiLaunchInput, setup: AgentDefinition): Promise<string[]> {
  const definition = await resolvePiDefinition(setup);
  const paths = sessionLaunchPaths(input.stateDir, input.sessionId);
  await buildSessionAgentDir(paths.agentDir, input.userAgentDir, definition);
  await mkdir(dirname(paths.systemPromptFile), { recursive: true });
  // A file, because Pi would read prompt text that happens to name an existing file.
  await writeFile(paths.systemPromptFile, definition.systemPrompt === "" ? EMPTY_SYSTEM_PROMPT : definition.systemPrompt);
  return [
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
}

function definitionExtensions(definition: ResolvedPiDefinition): string[] {
  const hasMcpServers = definition.mcpServers.length > 0;
  const codemodeExtensions = definition.isCodemodeEnabled ? [PI_CODEMODE_EXTENSION] : [];
  return [...definition.extensions, ...(hasMcpServers ? [PI_MCP_EXTENSION] : []), ...codemodeExtensions];
}

function toolArguments(definition: ResolvedPiDefinition): string[] {
  const hasToolSources =
    definition.tools.length > 0 ||
    definition.extensions.length > 0 ||
    definition.mcpServers.length > 0 ||
    definition.isCodemodeEnabled;
  if (!hasToolSources) return ["--no-tools"];
  const selectedTools = [...definition.tools, ...(definition.isCodemodeEnabled ? [PI_CODEMODE_TOOL] : [])];
  const toolSelection = selectedTools.length === 0 ? [] : ["--tools", selectedTools.map((tool) => `+${tool}`).join(",")];
  return ["--no-builtin-tools", ...toolSelection];
}

/** The environment without its unset variables, as a Pi process takes it. */
export function definedValues(environment: Record<string, string | undefined>): Record<string, string> {
  const definedEntries = Object.entries(environment).filter((entry): entry is [string, string] => entry[1] !== undefined);
  return Object.fromEntries(definedEntries);
}
