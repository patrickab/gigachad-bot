/**
 * A thread's agent definition as the t3 fork stores it: harness-bridge's translation of an `AgentDefinition` into the
 * fork's body, reproduced here since harness-bridge does not export it (`translateDefinition` in its
 * `src/t3/agentDefinition.ts`), and the fork's store of it: read from its file, written through its PUT route.
 *
 * - Consumes: the fork's `PUT /api/gigachad/threads/<thread id>/agent-definition` (204 stored, 400 refused) under the
 *   engine's service token; its stored files `<definitions directory>/<sha256 hex of the thread id>.json`
 * - Provides: `forkDefinition` and `isSameForkDefinition` for the thread setup refresh (`threadSetup.ts`);
 *   `forkDefinitionStore`, wired by the engine bridge (`index.ts`)
 *
 * Invariants:
 * - The body must equal harness-bridge's for the same definition (the test compares them): context files inlined as
 *   `<project_instructions path="...">` blocks after the system prompt, `contextFiles` empty, each driver's own tool
 *   names, tool `browser` as the reserved `browser` MCP entry, `extras` under the driver's key
 * - The agent dir entries and copies in `extras` are not checked again: `loadRole` has checked them
 * - The fork has no read route, so the stored file is read directly; a missing file is no definition (undefined)
 * - The fork re-encodes what it stores, so bodies compare as parsed JSON, `mcpServers` in any order
 */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { isAbsolute, join } from "node:path";
import { EngineError, type AgentDefinition, type BuiltinTool, type HarnessId, type Json, type McpServer } from "harness-bridge";
import { isRecord } from "../json.ts";

/** The body of the fork's agent-definition PUT, and of its stored file. */
export type ForkDefinition = {
  systemPrompt: string;
  tools: string[];
  skills: string[];
  contextFiles: string[];
  mcpServers: McpServer[];
  extras?: { [harnessKey: string]: Json };
};

/** The fork's stored definitions of threads. */
export type ForkDefinitionStore = {
  /** The thread's stored definition; undefined when it has none. */
  read(threadId: string): Promise<ForkDefinition | undefined>;
  /** Store `definition` for the thread; the fork's refusal is `invalid_input`, any other failure `unavailable`. */
  write(threadId: string, definition: ForkDefinition): Promise<void>;
};

type DriverKind = "pi" | "claudeAgent" | "codex";

const DRIVER_KIND_BY_BARE_HARNESS: Readonly<Record<string, DriverKind>> = {
  "pi-bare": "pi",
  "claude-bare": "claudeAgent",
  "codex-bare": "codex",
};

const TOOL_NAMES_BY_DRIVER: Readonly<Record<DriverKind, Partial<Record<BuiltinTool, string>>>> = {
  pi: { read: "read", write: "write", edit: "edit", bash: "bash", grep: "grep", find: "find", ls: "ls" },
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
  codex: {},
};

const BROWSER_TOOL = "browser";
const BROWSER_DRIVERS: ReadonlySet<DriverKind> = new Set(["pi", "claudeAgent"]);
const BROWSER_MCP_SERVER: McpServer = { name: "browser", url: "t3://browser" };
const EXTRAS_KEY_BY_DRIVER: Readonly<Partial<Record<DriverKind, string>>> = { pi: "pi" };

const HTTP_NO_CONTENT = 204;
const HTTP_BAD_REQUEST = 400;

/** The fork's body for `agent` on `harness`; rejects what that harness cannot load. */
export async function forkDefinition(harness: HarnessId, agent: AgentDefinition): Promise<ForkDefinition> {
  const driverKind = DRIVER_KIND_BY_BARE_HARNESS[harness];
  if (driverKind === undefined) throw new EngineError("invalid_input", `harness ${harness} is not bare`);
  const tools = agent.tools.filter((tool) => tool !== BROWSER_TOOL).map((tool) => harnessToolName(harness, driverKind, tool));
  const contextBlocks = await Promise.all(agent.contextFiles.map((file) => labelledContextBlock(file.path)));
  return {
    systemPrompt: [agent.systemPrompt, ...contextBlocks].filter((part) => part !== "").join("\n\n"),
    tools,
    skills: agent.skills.map((skill) => skill.path),
    contextFiles: [],
    mcpServers: [...agent.mcpServers, ...browserServers(harness, driverKind, agent.tools)],
    ...extrasField(harness, driverKind, agent.extras),
  };
}

/** Whether the fork's stored `stored` is `built`, compared as parsed JSON with `mcpServers` in any order. */
export function isSameForkDefinition(stored: ForkDefinition, built: ForkDefinition): boolean {
  const comparable = (definition: ForkDefinition) => {
    const parsed = JSON.parse(JSON.stringify(definition)) as ForkDefinition;
    return { ...parsed, mcpServers: parsed.mcpServers.toSorted((first, second) => first.name.localeCompare(second.name)) };
  };
  return Bun.deepEquals(comparable(stored), comparable(built));
}

/** The fork at `url` under the token `readToken` answers, its stored files in `directory`. */
export function forkDefinitionStore(options: { url: string; readToken: () => Promise<string>; directory: string }): ForkDefinitionStore {
  return {
    async read(threadId) {
      const path = join(options.directory, `${createHash("sha256").update(threadId).digest("hex")}.json`);
      let content: string;
      try {
        content = await readFile(path, "utf8");
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
        throw error;
      }
      const stored: unknown = JSON.parse(content);
      if (!isRecord(stored) || !Array.isArray(stored.mcpServers)) throw new Error(`${path} holds no agent definition`);
      return stored as ForkDefinition;
    },

    async write(threadId, definition) {
      const route = `/api/gigachad/threads/${encodeURIComponent(threadId)}/agent-definition`;
      let response: Response;
      try {
        response = await fetch(new URL(route, options.url), {
          method: "PUT",
          headers: { authorization: `Bearer ${await options.readToken()}`, "content-type": "application/json" },
          body: JSON.stringify(definition),
        });
      } catch (error) {
        throw new EngineError("unavailable", `the engine is unreachable at ${options.url}: ${String(error)}`);
      }
      if (response.status === HTTP_NO_CONTENT) return;
      const detail = await response.text().catch(() => "");
      const code = response.status === HTTP_BAD_REQUEST ? "invalid_input" : "unavailable";
      throw new EngineError(code, `the engine refused the agent definition (${response.status}): ${detail}`);
    },
  };
}

async function labelledContextBlock(path: string): Promise<string> {
  if (!isAbsolute(path)) throw new EngineError("invalid_input", `a context file path must be absolute, got ${path}`);
  const content = await readFile(path, "utf8").catch((error: unknown) => {
    throw new EngineError("invalid_input", `the context file ${path} cannot be read: ${String(error)}`);
  });
  return `<project_instructions path="${escapedPathAttribute(path)}">\n${content}\n</project_instructions>`;
}

function escapedPathAttribute(path: string): string {
  return path.replaceAll("&", "&amp;").replaceAll('"', "&quot;").replaceAll("<", "&lt;");
}

function harnessToolName(harness: HarnessId, driverKind: DriverKind, tool: BuiltinTool): string {
  const name = TOOL_NAMES_BY_DRIVER[driverKind][tool];
  if (name === undefined) throw new EngineError("invalid_input", `harness ${harness} has no built-in tool "${tool}"`);
  return name;
}

function browserServers(harness: HarnessId, driverKind: DriverKind, tools: readonly BuiltinTool[]): McpServer[] {
  if (!tools.includes(BROWSER_TOOL)) return [];
  if (!BROWSER_DRIVERS.has(driverKind)) throw new EngineError("invalid_input", `harness ${harness} has no built-in tool "browser"`);
  return [BROWSER_MCP_SERVER];
}

function extrasField(harness: HarnessId, driverKind: DriverKind, extras: Json | undefined): Pick<ForkDefinition, "extras"> {
  if (extras === undefined) return {};
  const extrasKey = EXTRAS_KEY_BY_DRIVER[driverKind];
  if (extrasKey === undefined) throw new EngineError("invalid_input", `harness ${harness} takes no extras`);
  return { extras: { [extrasKey]: extras } };
}
