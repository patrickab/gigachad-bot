// Decides whether Pi can apply an agent definition, and resolves it into the parts a Pi launch passes.
// - `createSession` and `setAgent` validate through `validatePiDefinition` before anything changes; the launch
//   resolves the stored definition again through `resolvePiDefinition` at every start, so both share one rule set
// - Refusals: a built-in tool Pi lacks (`web_fetch`, `web_search`, `browser`) is `unsupported` with field `tools` and
//   harness `pi-bare`; everything else is `invalid_input`: a relative or unreadable context file, a relative skill,
//   invalid `PiExtras` (shape, relative extension, `idleCommand`, `agentDirEntries`, `agentDirFiles`, resource
//   `settingsKeys`; an entry or file at or under a name `agentDir.ts` builds itself, e.g. `mcp.json`), MCP servers with duplicate names or a stdio command / argument starting with `~` (Pi replaces it
//   by the home directory and has no escape)
// - Context files are read on every resolve: each becomes a `<project_instructions path="...">` block (path escaped,
//   content verbatim) appended in definition order to the system prompt, parts joined by a blank line
// - Unknown `extras` keys (e.g. `agentDirCopies`) pass, as on the t3 side (`src/t3/agentDefinition.ts`, ported, not
//   imported); nothing here writes to the filesystem
// Used by the engine's session setup, by `launch.ts`, and by the context breakdown (`service/contextUsage.ts`), which
// sizes each context file by its block.
import { readFile } from "node:fs/promises";
import { isAbsolute } from "node:path";

import {
  agentDirEntryIssue,
  agentDirFileIssue,
  EngineError,
  overlappingAgentDirEntry,
  type AgentDefinition,
  type BuiltinTool,
  type HarnessId,
  type Json,
  type McpServer,
} from "harness-bridge";

import { BUILT_AGENT_DIR_NAMES } from "./agentDir";

export const PI_BARE_HARNESS = "pi-bare" as HarnessId;

/** Pi's names of the built-in tools it has; a tool left out has none in Pi. */
const PI_TOOL_NAMES: Readonly<Partial<Record<BuiltinTool, string>>> = {
  read: "read",
  write: "write",
  edit: "edit",
  bash: "bash",
  grep: "grep",
  find: "find",
  ls: "ls",
};

/** Settings keys that make Pi load resources, which a session loading exactly its definition must not. */
const RESOURCE_SETTINGS_KEYS: ReadonlySet<string> = new Set(["packages", "extensions", "skills", "prompts", "themes"]);

/** An extension command name, sent as `/<idleCommand>`: no leading `/`, no whitespace. */
const IDLE_COMMAND_PATTERN = /^[^/\s]\S*$/;

/** An agent definition as a Pi launch applies it; every check passed. */
export type ResolvedPiDefinition = {
  /** The system prompt followed by each context file's labelled block. */
  systemPrompt: string;
  /** Pi's names of the definition's built-in tools. */
  tools: string[];
  /** Skill directories, in definition order. */
  skills: string[];
  mcpServers: McpServer[];
  /** The definition's own extensions (`PiExtras.extensions`), in load order. */
  extensions: string[];
  idleCommand?: string;
  agentDirEntries: string[];
  agentDirFiles: { [relativePath: string]: string };
  /** `undefined`: the session's agent dir gets no `settings.json`. */
  settingsKeys?: string[];
};

/** Rejects `agent` as `createSession` and `setAgent` must for `pi-bare`; reads its context files. */
export async function validatePiDefinition(agent: AgentDefinition): Promise<void> {
  await resolvePiDefinition(agent);
}

/** The parts a Pi launch passes for `agent`; rejects what Pi cannot apply exactly. */
export async function resolvePiDefinition(agent: AgentDefinition): Promise<ResolvedPiDefinition> {
  const tools = agent.tools.map(piToolName);
  const skills = agent.skills.map((skill) => absolutePath(skill.path, "skill directory"));
  assertValidMcpServers(agent.mcpServers);
  const extras = resolvePiExtras(agent.extras);
  const contextBlocks = await Promise.all(agent.contextFiles.map((file) => labelledContextBlock(file.path)));
  const systemPrompt = [agent.systemPrompt, ...contextBlocks].filter((part) => part !== "").join("\n\n");
  return { systemPrompt, tools, skills, mcpServers: agent.mcpServers, ...extras };
}

function piToolName(tool: BuiltinTool): string {
  const name = PI_TOOL_NAMES[tool];
  if (name === undefined) throw unappliedField("tools", `it has no built-in tool "${tool}"`);
  return name;
}

function absolutePath(path: string, kind: string): string {
  if (!isAbsolute(path)) throw new EngineError("invalid_input", `A ${kind} path must be absolute, got ${path}`);
  return path;
}

/** The context file at `path` as the contract's `<project_instructions>` block, its content verbatim. */
export async function labelledContextBlock(path: string): Promise<string> {
  absolutePath(path, "context file");
  const content = await readFile(path, "utf8").catch((error: unknown) => {
    throw new EngineError("invalid_input", `The context file ${path} cannot be read: ${String(error)}`);
  });
  return `<project_instructions path="${escapedPathAttribute(path)}">\n${content}\n</project_instructions>`;
}

function escapedPathAttribute(path: string): string {
  return path.replaceAll("&", "&amp;").replaceAll('"', "&quot;").replaceAll("<", "&lt;");
}

function assertValidMcpServers(servers: McpServer[]): void {
  const seenNames = new Set<string>();
  for (const server of servers) {
    if (seenNames.has(server.name)) {
      throw new EngineError("invalid_input", `The MCP server name "${server.name}" appears more than once`);
    }
    seenNames.add(server.name);
    if ("command" in server && [server.command, ...server.args].some(isHomeRelative)) {
      const reason = "starts its command or an argument with ~, which Pi would replace by the home directory";
      throw new EngineError("invalid_input", `The MCP server "${server.name}" ${reason}; use an absolute path`);
    }
  }
}

function isHomeRelative(value: string): boolean {
  return value === "~" || value.startsWith("~/");
}

type ResolvedPiExtras = Pick<
  ResolvedPiDefinition,
  "extensions" | "idleCommand" | "agentDirEntries" | "agentDirFiles" | "settingsKeys"
>;

/** The `PiExtras` fields of `extras`, none when absent; rejects a value that is no valid `PiExtras`. */
function resolvePiExtras(extras: Json | undefined): ResolvedPiExtras {
  if (extras === undefined) return { extensions: [], agentDirEntries: [], agentDirFiles: {} };
  if (!isJsonObject(extras)) {
    throw new EngineError("invalid_input", `extras must be a mapping of PiExtras fields, got ${JSON.stringify(extras)}`);
  }
  const agentDirEntries = validAgentDirEntries(extras.agentDirEntries);
  const resolved: ResolvedPiExtras = {
    extensions: validExtensions(extras.extensions),
    agentDirEntries,
    agentDirFiles: validAgentDirFiles(extras.agentDirFiles, agentDirEntries),
  };
  if (extras.idleCommand !== undefined) resolved.idleCommand = validIdleCommand(extras.idleCommand);
  if (extras.settingsKeys !== undefined) resolved.settingsKeys = validSettingsKeys(extras.settingsKeys);
  return resolved;
}

function isJsonObject(value: Json | undefined): value is { [key: string]: Json } {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isStringList(value: Json | undefined): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function validExtensions(extensions: Json | undefined): string[] {
  if (!isStringList(extensions)) {
    throw new EngineError("invalid_input", `extras.extensions must be a list of paths, got ${JSON.stringify(extensions)}`);
  }
  return extensions.map((extension) => absolutePath(extension, "extension"));
}

function validIdleCommand(idleCommand: Json): string {
  if (typeof idleCommand !== "string" || !IDLE_COMMAND_PATTERN.test(idleCommand)) {
    const expected = "a command name without a leading / or whitespace";
    throw new EngineError("invalid_input", `extras.idleCommand must be ${expected}, got ${JSON.stringify(idleCommand)}`);
  }
  return idleCommand;
}

/** The Pi extras' `agentDirEntries` (none when absent); rejects a value that is no list of valid entries. */
function validAgentDirEntries(entries: Json | undefined): string[] {
  if (entries === undefined) return [];
  if (!isStringList(entries)) {
    throw new EngineError("invalid_input", `extras.agentDirEntries must be a list of strings, got ${JSON.stringify(entries)}`);
  }
  for (const entry of entries) {
    const issue = agentDirEntryIssue(entry) ?? builtNameIssue(entry);
    if (issue !== null) throw new EngineError("invalid_input", `Invalid extras.agentDirEntries entry "${entry}": ${issue}`);
  }
  return entries;
}

/** The Pi extras' `agentDirFiles` (none when absent); rejects invalid paths and paths overlapping `agentDirEntries`. */
function validAgentDirFiles(files: Json | undefined, agentDirEntries: string[]): { [relativePath: string]: string } {
  if (files === undefined) return {};
  const isPathToContentMap = isJsonObject(files) && Object.values(files).every((content) => typeof content === "string");
  if (!isPathToContentMap) {
    throw new EngineError("invalid_input", `extras.agentDirFiles must map paths to string contents, got ${JSON.stringify(files)}`);
  }
  for (const path of Object.keys(files)) {
    const issue = agentDirFileIssue(path) ?? builtNameIssue(path);
    if (issue !== null) throw new EngineError("invalid_input", `Invalid extras.agentDirFiles path "${path}": ${issue}`);
    const overlappingEntry = overlappingAgentDirEntry(path, agentDirEntries);
    if (overlappingEntry !== null) {
      const reason = `it overlaps the extras.agentDirEntries entry "${overlappingEntry}"`;
      throw new EngineError("invalid_input", `Invalid extras.agentDirFiles path "${path}": ${reason}`);
    }
  }
  return files as { [relativePath: string]: string };
}

/** Why `path` lies at or under a name the session's agent dir build places itself, or `null` when it does not. */
function builtNameIssue(path: string): string | null {
  const firstSegment = path.split("/").find((segment) => segment !== "" && segment !== ".");
  if (firstSegment === undefined || !BUILT_AGENT_DIR_NAMES.has(firstSegment)) return null;
  return `must not lie at or under ${firstSegment}, which the session's agent dir holds itself`;
}

function validSettingsKeys(settingsKeys: Json): string[] {
  if (!isStringList(settingsKeys) || settingsKeys.includes("")) {
    throw new EngineError("invalid_input", `extras.settingsKeys must be a list of non-empty strings, got ${JSON.stringify(settingsKeys)}`);
  }
  const resourceKey = settingsKeys.find((key) => RESOURCE_SETTINGS_KEYS.has(key));
  if (resourceKey !== undefined) {
    throw new EngineError("invalid_input", `extras.settingsKeys must not hold "${resourceKey}": it makes Pi load resources`);
  }
  return settingsKeys;
}

function unappliedField(field: keyof AgentDefinition, reason: string): EngineError {
  const message = `Harness ${PI_BARE_HARNESS} cannot apply the agent definition's field "${field}": ${reason}`;
  return new EngineError("unsupported", message, undefined, { field, harness: PI_BARE_HARNESS });
}
