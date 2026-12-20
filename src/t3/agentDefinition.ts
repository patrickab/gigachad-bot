// The one place that decides whether the fork can honour an agent definition, and that hands it to the fork.
// - Only the bare instances (`pi-bare`, `claude-bare`, `codex-bare`) load exactly a thread's definition; a session
//   on any other harness is refused, it would load more than its definition
// - The definition is translated to the fork's body (paths for skills and context files, each harness's own tool
//   names, `extras` under the harness's key) and PUT for the thread id before the thread launches
// - The built-in tool `browser` is no harness tool: it becomes the fork's reserved MCP entry (`url: "t3://browser"`,
//   name `browser`), which a bare launch connects to the thread's browser-only T3 MCP endpoint. Only the Pi and Claude
//   launches do; a consumer MCP server also named `browser` makes the fork refuse the definition (`invalid_input`)
// - A field the harness cannot apply is refused here, before anything reaches the fork: the fork would report it
//   only as the untyped failure text of the thread's first run
// - The fork has no route to read a definition back and a forked thread does not inherit one, so each connection
//   remembers the definitions it PUT and copies the source's to a fork (`ThreadDefinitions`)
// Used by `engine.ts` (createSession, each harness's capabilities) and `checkpoints.ts` (fork).
import {
  EngineError,
  type AgentDefinition,
  type BuiltinTool,
  type HarnessId,
  type Json,
  type McpServer,
} from "harness-bridge";

import { translatingWireErrors, unsupported } from "./errors";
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

/** Whether the fork launches `harness` bare, so a session can be created on it. */
export function isBareHarness(harness: HarnessId): boolean {
  return Object.hasOwn(DRIVER_KIND_BY_BARE_HARNESS, harness);
}

/** The fork's body for `agent` on `harness`; rejects what that harness cannot load exactly. */
export function translateDefinition(harness: HarnessId, agent: AgentDefinition): T3AgentDefinition {
  const driverKind = DRIVER_KIND_BY_BARE_HARNESS[harness];
  if (driverKind === undefined) {
    throw new EngineError("invalid_input", `Harness ${harness} is not bare: it would load more than the definition`);
  }
  const harnessTools = agent.tools.filter((tool) => tool !== "browser");
  return {
    systemPrompt: agent.systemPrompt,
    tools: harnessTools.map((tool) => harnessToolName(harness, driverKind, tool)),
    skills: agent.skills.map((skill) => skill.path),
    contextFiles: agent.contextFiles.map((file) => file.path),
    mcpServers: [...agent.mcpServers, ...browserServers(harness, driverKind, agent.tools)],
    ...extrasFields(harness, driverKind, agent.extras),
  };
}

/** The definitions this connection PUT to the fork, by thread id. */
export class ThreadDefinitions {
  private readonly byThreadId = new Map<string, T3AgentDefinition>();

  constructor(private readonly wire: Wire) {}

  /** Stores `definition` on the fork for `threadId`, which need not exist yet. */
  async put(threadId: string, definition: T3AgentDefinition): Promise<void> {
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
  }

  /** Gives `targetThreadId` the definition of `sourceThreadId`; rejects when this connection does not hold it. */
  async copy(sourceThreadId: string, targetThreadId: string): Promise<void> {
    const definition = this.byThreadId.get(sourceThreadId);
    if (definition === undefined) {
      throw unsupported("fork", `session ${sourceThreadId} was not created through this connection, so its agent definition is unknown`);
    }
    await this.put(targetThreadId, definition);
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
  return { extras: { [extrasKey]: extras } };
}

function unappliedField(harness: HarnessId, field: keyof AgentDefinition, reason: string): EngineError {
  const message = `Harness ${harness} cannot apply the agent definition's field "${field}": ${reason}`;
  return new EngineError("unsupported", message, undefined, { field, harness });
}
