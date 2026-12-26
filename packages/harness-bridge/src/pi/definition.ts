// Decides whether Pi can apply an agent definition, and resolves it into the parts a Pi launch passes.
// - `createSession` and `setAgent` validate through `validatePiDefinition` before anything changes; the launch
//   resolves the stored definition again through `resolvePiDefinition` at every start, so both share one rule set
// - Refusals: a built-in tool Pi lacks (`web_fetch`, `web_search`, `browser`) is `unsupported` with field `tools` and
//   harness `pi-bare`; everything else is `invalid_input`: a relative or unreadable context file, a relative skill,
//   invalid `PiExtras` (shape, relative extension, non-boolean `codemode`, `slice`, `idleCommand`, `agentDirEntries`,
//   `agentDirFiles`, resource `settingsKeys`; an entry or file at or under a name `agentDir.ts` builds itself,
//   e.g. `mcp.json`), MCP servers with a name outside `[A-Za-z0-9_-]+`, two names equal once `-` reads as `_` (Pi drops such servers silently after
//   start), or a stdio command / argument starting with `~` (Pi replaces it by the home directory and has no escape)
// - Pi's built-in tools carry the contract's names, so a tool passes under its own name
// - `toolLimit`: `tools` holds only the built-ins it allows; the launch applies it to every other tool (`launch.ts`)
// - Context files are read on every resolve: each becomes a `<project_instructions path="...">` block (path escaped,
//   content verbatim) appended in definition order to the system prompt, parts joined by a blank line
// - Unknown `extras` keys (e.g. `agentDirCopies`) pass; nothing here writes to the filesystem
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

import { isPlainObject } from "../values";
import { BUILT_AGENT_DIR_NAMES } from "./agentDir";

export const PI_BARE_HARNESS = "pi-bare" as HarnessId;

/** The built-in tools Pi has, under the contract's names; a tool left out has none in Pi. */
export const PI_BUILTIN_TOOLS: readonly BuiltinTool[] = ["read", "write", "edit", "bash", "grep", "find", "ls"];

/** An MCP server name Pi accepts: it builds tool names and namespaces from it. */
const MCP_SERVER_NAME_PATTERN = /^[A-Za-z0-9_-]+$/;

/** Settings keys that make Pi load resources, which a session loading exactly its definition must not. */
const RESOURCE_SETTINGS_KEYS: ReadonlySet<string> = new Set(["packages", "extensions", "skills", "prompts", "themes"]);

/** An extension command name, sent as `/<idleCommand>`: no leading `/`, no whitespace. */
const IDLE_COMMAND_PATTERN = /^[^/\s]\S*$/;

/** A systemd slice unit: each dash nests it one level, so no part between dashes is empty. */
const SLICE_NAME_PATTERN = /^[A-Za-z0-9_]+(-[A-Za-z0-9_]+)*\.slice$/;

/** An agent definition as a Pi launch applies it; every check passed. */
export type ResolvedPiDefinition = {
  /** The system prompt followed by each context file's labelled block. */
  systemPrompt: string;
  /** Pi's names of the definition's built-in tools that `toolLimit` allows. */
  tools: string[];
  toolLimit?: AgentDefinition["toolLimit"];
  /** Skill directories, in definition order. */
  skills: string[];
  mcpServers: McpServer[];
  /** The definition's own extensions (`PiExtras.extensions`), in load order. */
  extensions: string[];
  /** `PiExtras.codemode`: the launch also loads Pi's built-in codemode; off when absent. */
  isCodemodeEnabled: boolean;
  idleCommand?: string;
  slice?: string;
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
  const tools = agent.tools.map(piTool).filter((tool) => isAllowedByLimit(tool, agent.toolLimit));
  const skills = agent.skills.map((skill) => absolutePath(skill.path, "skill directory"));
  assertValidMcpServers(agent.mcpServers);
  const extras = resolvePiExtras(agent.extras);
  const contextBlocks = await Promise.all(agent.contextFiles.map((file) => labelledContextBlock(file.path)));
  const systemPrompt = [agent.systemPrompt, ...contextBlocks].filter((part) => part !== "").join("\n\n");
  return { systemPrompt, tools, toolLimit: agent.toolLimit, skills, mcpServers: agent.mcpServers, ...extras };
}

export function isAllowedByLimit(tool: string, toolLimit: AgentDefinition["toolLimit"]): boolean {
  if (toolLimit === undefined) return true;
  return "only" in toolLimit ? toolLimit.only.includes(tool) : !toolLimit.except.includes(tool);
}

function piTool(tool: BuiltinTool): string {
  if (!PI_BUILTIN_TOOLS.includes(tool)) throw unappliedField("tools", `it has no built-in tool "${tool}"`);
  return tool;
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
  const namesByNamespace = new Map<string, string>();
  for (const server of servers) {
    if (!MCP_SERVER_NAME_PATTERN.test(server.name)) {
      const expected = "letters, digits, _ and - only";
      throw new EngineError("invalid_input", `The MCP server name "${server.name}" must consist of ${expected}`);
    }
    const namespace = mcpNamespace(server.name);
    const clashingName = namesByNamespace.get(namespace);
    if (clashingName !== undefined) {
      const reason =
        clashingName === server.name
          ? "appears more than once"
          : `clashes with "${clashingName}": Pi reads - and _ in server names alike`;
      throw new EngineError("invalid_input", `The MCP server name "${server.name}" ${reason}`);
    }
    namesByNamespace.set(namespace, server.name);
    if ("command" in server && [server.command, ...server.args].some(isHomeRelative)) {
      const reason = "starts its command or an argument with ~, which Pi would replace by the home directory";
      throw new EngineError("invalid_input", `The MCP server "${server.name}" ${reason}; use an absolute path`);
    }
  }
}

/** The namespace Pi gives a server's tools; two servers sharing one make Pi drop the later. */
function mcpNamespace(serverName: string): string {
  return serverName.replaceAll("-", "_");
}

function isHomeRelative(value: string): boolean {
  return value === "~" || value.startsWith("~/");
}

type ResolvedPiExtras = Pick<
  ResolvedPiDefinition,
  "extensions" | "isCodemodeEnabled" | "idleCommand" | "slice" | "agentDirEntries" | "agentDirFiles" | "settingsKeys"
>;

/** The `PiExtras` fields of `extras`, none when absent; rejects a value that is no valid `PiExtras`. */
function resolvePiExtras(extras: Json | undefined): ResolvedPiExtras {
  if (extras === undefined) return { extensions: [], isCodemodeEnabled: false, agentDirEntries: [], agentDirFiles: {} };
  if (!isPlainObject(extras)) {
    throw new EngineError("invalid_input", `extras must be a mapping of PiExtras fields, got ${JSON.stringify(extras)}`);
  }
  const agentDirEntries = validAgentDirEntries(extras.agentDirEntries);
  const resolved: ResolvedPiExtras = {
    extensions: validExtensions(extras.extensions),
    isCodemodeEnabled: validCodemode(extras.codemode),
    agentDirEntries,
    agentDirFiles: validAgentDirFiles(extras.agentDirFiles, agentDirEntries),
  };
  if (extras.idleCommand !== undefined) resolved.idleCommand = validIdleCommand(extras.idleCommand);
  if (extras.slice !== undefined) resolved.slice = validSlice(extras.slice);
  if (extras.settingsKeys !== undefined) resolved.settingsKeys = validSettingsKeys(extras.settingsKeys);
  return resolved;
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

function validCodemode(codemode: Json | undefined): boolean {
  if (codemode === undefined) return false;
  if (typeof codemode !== "boolean") {
    throw new EngineError("invalid_input", `extras.codemode must be a boolean, got ${JSON.stringify(codemode)}`);
  }
  return codemode;
}

function validIdleCommand(idleCommand: Json): string {
  if (typeof idleCommand !== "string" || !IDLE_COMMAND_PATTERN.test(idleCommand)) {
    const expected = "a command name without a leading / or whitespace";
    throw new EngineError("invalid_input", `extras.idleCommand must be ${expected}, got ${JSON.stringify(idleCommand)}`);
  }
  return idleCommand;
}

function validSlice(slice: Json): string {
  if (typeof slice !== "string" || !SLICE_NAME_PATTERN.test(slice)) {
    throw new EngineError("invalid_input", `extras.slice must name a systemd slice such as a-b.slice, got ${JSON.stringify(slice)}`);
  }
  return slice;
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
  const isPathToContentMap =
    isPlainObject(files) && Object.values(files).every((content) => typeof content === "string");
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
