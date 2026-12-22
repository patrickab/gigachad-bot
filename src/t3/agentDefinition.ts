// The one place that decides whether the fork can honour an agent definition, and that hands it to the fork.
// - Only the bare instances (`pi-bare`, `claude-bare`, `codex-bare`) load exactly a thread's definition; a session
//   on any other harness is refused, it would load more than its definition
// - The definition is translated to the fork's body (paths for skills, each harness's own tool names, `extras` under
//   the harness's key) and PUT for the thread id before the thread launches
// - Context files are read here, not by the fork: each becomes a `<project_instructions path="...">` block (path
//   escaped, content verbatim) appended in definition order to the system prompt, parts joined by a blank line. The
//   body's `contextFiles` stays empty, since the fork would add each file a second time, unlabelled. Same for every
//   harness; a relative or unreadable path rejects `invalid_input`. Read once: a later edit reaches new sessions only
// - The built-in tool `browser` is no harness tool: it becomes the fork's reserved MCP entry (`url: "t3://browser"`,
//   name `browser`), which a bare launch connects to the thread's browser-only T3 MCP endpoint. Only the Pi and Claude
//   launches do; a consumer MCP server also named `browser` makes the fork refuse the definition (`invalid_input`)
// - Pi `extras.agentDirEntries` must be a list of strings that `agentDirEntryIssue` accepts, else `invalid_input`
//   names the entry: the fork would link whatever it is given into the thread's agent dir
// - Pi `extras.agentDirFiles` must map paths to string contents, each path accepted by `agentDirFileIssue` and not
//   overlapping an `agentDirEntries` entry (`overlappingAgentDirEntry`), else `invalid_input` names the path: the
//   fork writes each file into the thread's agent dir, and through a linked entry it would reach the user's. Valid
//   files and unknown extras keys (e.g. `agentDirCopies`) pass unchanged; nothing here touches the filesystem for them
// - A field the harness cannot apply is refused here, before anything reaches the fork: the fork would report it
//   only as the untyped failure text of the thread's first run
// - The fork has no route to read a definition back and a forked thread does not inherit one, so each connection
//   remembers the definitions it PUT and copies the source's to a fork (`ThreadDefinitions`); `setAgent`
//   (`sessionSetup.ts`) PUTs a new one for an existing thread, which replaces the held one
// - Beside a gated session's definition it keeps the session's tool gate (`ToolGate`), so a replaced definition can
//   carry the gate again: the fork cannot give it back either
// - Beside each body it keeps the parts it was made from (`HeldDefinition`: the body alone has lost the context file
//   paths and skill names); a held body object must stay the one `translateDefinition` returned
// Used by `engine.ts` (createSession, each harness's capabilities), `nativeImport.ts`, `checkpoints.ts` (fork) and
// `contextBreakdown.ts` (the held parts it estimates).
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

import { translatingWireErrors, unsupported } from "./errors";
import type { ToolGate } from "./runHooks";
import type { Wire } from "./wire";

type DriverKind = "pi" | "claudeAgent" | "codex";

/** Provider instances the fork launches bare, by the driver kind that runs them. */
const DRIVER_KIND_BY_BARE_HARNESS: Readonly<Record<string, DriverKind>> = {
  "pi-bare": "pi",
  "claude-bare": "claudeAgent",
  "codex-bare": "codex",
};

/** Each driver's own name of the built-in tools it can enable; a tool left out has none there. */
const TOOL_NAMES_BY_DRIVER: Readonly<Record<DriverKind, Partial<Record<BuiltinTool, string>>>> = {
  pi: { read: "read", write: "write", edit: "edit", bash: "bash", grep: "grep", find: "find", ls: "ls" },
  // Claude Code's built-ins as the fork's apps/server/src/gigachad/claudeBare.ts accepts them; it has no `ls`.
  claudeAgent: {
    read: "Read",
    write: "Write",
    edit: "Edit",
    bash: "Bash",
    grep: "Grep",
    find: "Glob",
    web_fetch: "WebFetch",
    web_search: "WebSearch",
  },
  // Codex has no tool allowlist: it always keeps all its built-ins, so none can be listed.
  codex: {},
};

/** The drivers whose bare launch connects the fork's reserved browser MCP entry. */
const BROWSER_DRIVERS: ReadonlySet<DriverKind> = new Set(["pi", "claudeAgent"]);
const BROWSER_MCP_SERVER: McpServer = { name: "browser", url: "t3://browser" };

/** The drivers whose `extras` the fork reads, under this key of its `extras`. */
const EXTRAS_KEY_BY_DRIVER: Readonly<Partial<Record<DriverKind, string>>> = { pi: "pi" };

const DEFINITION_ROUTE = (threadId: string) => `/api/gigachad/threads/${encodeURIComponent(threadId)}/agent-definition`;
const HTTP_NO_CONTENT = 204;
const HTTP_BAD_REQUEST = 400;

/** The body of the fork's agent-definition PUT. */
export type T3AgentDefinition = {
  systemPrompt: string;
  tools: string[];
  skills: string[];
  contextFiles: string[];
  mcpServers: McpServer[];
  extras?: { [harnessKey: string]: Json };
};

/** The definition parts a body was made from, each context file as the labelled block the harness gets. */
export type HeldDefinition = Pick<AgentDefinition, "systemPrompt" | "tools" | "skills" | "mcpServers"> & {
  contextFiles: { path: string; block: string }[];
};

/** Kept beside the body rather than in it: the body goes to the fork as it is. */
const heldDefinitionByBody = new WeakMap<T3AgentDefinition, HeldDefinition>();

/** The driver that runs `harness` bare; `undefined` for a harness the fork does not launch bare. */
export function driverKindOf(harness: HarnessId): DriverKind | undefined {
  return DRIVER_KIND_BY_BARE_HARNESS[harness];
}

/** Whether the fork launches `harness` bare, so a session can be created on it. */
export function isBareHarness(harness: HarnessId): boolean {
  return Object.hasOwn(DRIVER_KIND_BY_BARE_HARNESS, harness);
}

/** The fork's body for `agent` on `harness`; rejects what that harness cannot load exactly. */
export async function translateDefinition(harness: HarnessId, agent: AgentDefinition): Promise<T3AgentDefinition> {
  const driverKind = DRIVER_KIND_BY_BARE_HARNESS[harness];
  if (driverKind === undefined) {
    throw new EngineError("invalid_input", `Harness ${harness} is not bare: it would load more than the definition`);
  }
  const harnessTools = agent.tools.filter((tool) => tool !== "browser");
  const tools = harnessTools.map((tool) => harnessToolName(harness, driverKind, tool));
  const mcpServers = [...agent.mcpServers, ...browserServers(harness, driverKind, agent.tools)];
  const extras = extrasFields(harness, driverKind, agent.extras);
  const contextBlocks = await Promise.all(agent.contextFiles.map((file) => labelledContextBlock(file.path)));
  const body: T3AgentDefinition = {
    systemPrompt: [agent.systemPrompt, ...contextBlocks].filter((part) => part !== "").join("\n\n"),
    tools,
    skills: agent.skills.map((skill) => skill.path),
    contextFiles: [],
    mcpServers,
    ...extras,
  };
  heldDefinitionByBody.set(body, {
    systemPrompt: agent.systemPrompt,
    tools: agent.tools,
    skills: agent.skills,
    mcpServers: agent.mcpServers,
    contextFiles: agent.contextFiles.map((file, index) => ({ path: file.path, block: contextBlocks[index]! })),
  });
  return body;
}

/** The context file at `path` as the contract's `<project_instructions>` block, its content verbatim. */
async function labelledContextBlock(path: string): Promise<string> {
  if (!isAbsolute(path)) {
    throw new EngineError("invalid_input", `A context file path must be absolute, got ${path}`);
  }
  const content = await readFile(path, "utf8").catch((error: unknown) => {
    throw new EngineError("invalid_input", `The context file ${path} cannot be read: ${String(error)}`);
  });
  return `<project_instructions path="${escapedPathAttribute(path)}">\n${content}\n</project_instructions>`;
}

function escapedPathAttribute(path: string): string {
  return path.replaceAll("&", "&amp;").replaceAll('"', "&quot;").replaceAll("<", "&lt;");
}

/** The definitions this connection PUT to the fork, by thread id, each with the tool gate it was built with. */
export class ThreadDefinitions {
  private readonly byThreadId = new Map<string, T3AgentDefinition>();
  private readonly toolGateByThreadId = new Map<string, ToolGate>();

  constructor(private readonly wire: Wire) {}

  /** Stores `definition` on the fork for `threadId`, which need not exist yet; `toolGate` when the session is gated. */
  async put(threadId: string, definition: T3AgentDefinition, toolGate?: ToolGate): Promise<void> {
    const response = await translatingWireErrors(
      this.wire.http(DEFINITION_ROUTE(threadId), {
        method: "PUT",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(definition),
      }),
    );
    if (response.status === HTTP_BAD_REQUEST) {
      const refusal = (await response.json().catch(() => ({}))) as { error?: string; detail?: string };
      throw new EngineError("invalid_input", `The fork refused the agent definition: ${refusal.detail ?? refusal.error}`);
    }
    if (response.status !== HTTP_NO_CONTENT) {
      throw new EngineError("unavailable", `Storing the agent definition answered ${response.status}`);
    }
    this.byThreadId.set(threadId, definition);
    if (toolGate === undefined) this.toolGateByThreadId.delete(threadId);
    else this.toolGateByThreadId.set(threadId, toolGate);
  }

  /** The tool gate of the definition this connection PUT for `threadId`; `undefined` when ungated or not held. */
  heldToolGateOf(threadId: string): ToolGate | undefined {
    return this.toolGateByThreadId.get(threadId);
  }

  /** The parts of the definition this connection PUT for `threadId`; `undefined` when it holds none. */
  held(threadId: string): HeldDefinition | undefined {
    const body = this.byThreadId.get(threadId);
    return body === undefined ? undefined : heldDefinitionByBody.get(body);
  }

  /** Gives `targetThreadId` the definition of `sourceThreadId`; rejects when this connection does not hold it. */
  async copy(sourceThreadId: string, targetThreadId: string): Promise<void> {
    const definition = this.byThreadId.get(sourceThreadId);
    if (definition === undefined) {
      throw unsupported("fork", `session ${sourceThreadId} was not created through this connection, so its agent definition is unknown`);
    }
    await this.put(targetThreadId, definition, this.heldToolGateOf(sourceThreadId));
  }
}

function harnessToolName(harness: HarnessId, driverKind: DriverKind, tool: BuiltinTool): string {
  const name = TOOL_NAMES_BY_DRIVER[driverKind][tool];
  if (name === undefined) throw unappliedField(harness, "tools", `it has no built-in tool "${tool}"`);
  return name;
}

/** The reserved browser entry when `tools` asks for the browser; rejects a harness whose launch cannot connect it. */
function browserServers(harness: HarnessId, driverKind: DriverKind, tools: BuiltinTool[]): McpServer[] {
  if (!tools.includes("browser")) return [];
  if (!BROWSER_DRIVERS.has(driverKind)) throw unappliedField(harness, "tools", 'it has no built-in tool "browser"');
  return [BROWSER_MCP_SERVER];
}

function extrasFields(
  harness: HarnessId,
  driverKind: DriverKind,
  extras: Json | undefined,
): Pick<T3AgentDefinition, "extras"> {
  if (extras === undefined) return {};
  const extrasKey = EXTRAS_KEY_BY_DRIVER[driverKind];
  if (extrasKey === undefined) throw unappliedField(harness, "extras", "it takes no extras");
  if (driverKind === "pi" && isJsonObject(extras)) {
    const entries = validAgentDirEntries(extras.agentDirEntries);
    assertValidAgentDirFiles(extras.agentDirFiles, entries);
  }
  return { extras: { [extrasKey]: extras } };
}

function isJsonObject(value: Json | undefined): value is { [key: string]: Json } {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The Pi extras' `agentDirEntries` (none when absent); rejects a value that is no list of valid entries. */
function validAgentDirEntries(entries: Json | undefined): string[] {
  if (entries === undefined) return [];
  if (!Array.isArray(entries) || !entries.every((entry) => typeof entry === "string")) {
    throw new EngineError("invalid_input", `extras.agentDirEntries must be a list of strings, got ${JSON.stringify(entries)}`);
  }
  for (const entry of entries as string[]) {
    const issue = agentDirEntryIssue(entry);
    if (issue !== null) throw new EngineError("invalid_input", `Invalid extras.agentDirEntries entry "${entry}": ${issue}`);
  }
  return entries as string[];
}

/** Rejects Pi `agentDirFiles` that are no map of valid paths to contents, or whose paths overlap `agentDirEntries`. */
function assertValidAgentDirFiles(files: Json | undefined, agentDirEntries: string[]): void {
  if (files === undefined) return;
  const isPathToContentMap = isJsonObject(files) && Object.values(files).every((content) => typeof content === "string");
  if (!isPathToContentMap) {
    throw new EngineError("invalid_input", `extras.agentDirFiles must map paths to string contents, got ${JSON.stringify(files)}`);
  }
  for (const path of Object.keys(files)) {
    const issue = agentDirFileIssue(path);
    if (issue !== null) throw new EngineError("invalid_input", `Invalid extras.agentDirFiles path "${path}": ${issue}`);
    const overlappingEntry = overlappingAgentDirEntry(path, agentDirEntries);
    if (overlappingEntry !== null) {
      const reason = `it overlaps the extras.agentDirEntries entry "${overlappingEntry}"`;
      throw new EngineError("invalid_input", `Invalid extras.agentDirFiles path "${path}": ${reason}`);
    }
  }
}

function unappliedField(harness: HarnessId, field: keyof AgentDefinition, reason: string): EngineError {
  const message = `Harness ${harness} cannot apply the agent definition's field "${field}": ${reason}`;
  return new EngineError("unsupported", message, undefined, { field, harness });
}
