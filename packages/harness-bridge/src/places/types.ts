// Public types of places, the sources an agent thread's setup is merged from: a thread's deviations, the resolved place
// with where each value came from, and `PlaceError`.
import type { AgentId, AgentIssue, AgentRef, AgentRegistry } from "../agents/types";
import type { AgentDefinition, BuiltinTool, HarnessId, Json, McpServer, ModelId, ThinkingLevel } from "../contract";

/** In precedence order, lowest first. */
export type PlaceName = "global" | "role" | "project" | "agent" | "thread";
export type PlaceSource =
  | { place: "global"; path: string }
  | { place: "role"; path: string; name: string }
  /** `commit`: the commit of the default branch the file was read from. */
  | { place: "project"; path: string; commit: string }
  /** `version`: null for an agent read live. */
  | { place: "agent"; id: AgentId; version: string | null }
  | { place: "thread" };

/**
 * Items of lower layers to leave out; what the hiding layer lists itself stays.
 * - `"*"` in `tools`, `mcpServers`, `skills`, `contextFiles` or a server's list of `serverTools` hides every such item
 *   (of that server); in `harness` it is an ordinary item
 * - `contextFiles`: absolute paths (the `item` of a provenance entry), or `workspace:<path>`; a place or role file cannot
 *   write `"*"` here
 */
export type PlaceHide = {
  tools?: string[];
  mcpServers?: string[];
  serverTools?: { [server: string]: string[] };
  skills?: string[];
  contextFiles?: string[];
  harness?: { [harnessId: string]: { [extrasListKey: string]: string[] } };
};

/** What one thread sets itself, above every file. Paths are absolute. */
export type ThreadDeviations = {
  /** Role file path. */
  role?: string;
  harness?: HarnessId;
  model?: ModelId;
  thinking?: ThinkingLevel;
  /** True: the caller should start the thread in a workspace of its own. */
  worktree?: boolean;
  systemPrompt?: string;
  tools?: BuiltinTool[];
  mcpServers?: McpServer[];
  serverTools?: { [server: string]: string[] };
  /** Only these tools of the named MCP server; of several layers naming a server the highest wins. */
  mcpTools?: { [mcpServer: string]: string[] };
  skills?: string[];
  contextFiles?: string[];
  harnessBlocks?: { [harnessId: string]: { contextFiles?: string[]; extras?: { [key: string]: Json } } };
  hide?: PlaceHide;
};

/**
 * Opaque; compare with === only. Changes when a layer is added, dropped or edited, but not when a file it refers to is
 * edited, except the prompt files of the agent.
 */
export type ConfigVersion = string & { readonly __configVersion: unique symbol };

/** The entries of one list's items stand in the order of the definition, the hidden ones behind them. */
export type ProvenanceEntry = {
  field:
    | "harness"
    | "model"
    | "thinking"
    | "worktree"
    | "systemPrompt"
    | "tools"
    | "mcpServers"
    | "serverTools"
    | "skills"
    | "contextFiles"
    | `extras.${string}`;
  /** The item's identity, for additive fields. */
  item?: string;
  /** The layer that set or added it. */
  from: PlaceSource;
  /** Present when hidden: the entry is not in the definition. */
  hiddenBy?: PlaceSource;
};

export type ResolvedPlace = {
  harness: HarnessId;
  model: ModelId;
  thinking?: ThinkingLevel;
  /** Whether the caller should start the thread in a workspace of its own; false when no layer says so. */
  worktree: boolean;
  /** Without tool server grants: `mcpServers` holds the layers' own only. */
  definition: AgentDefinition;
  /** Tool names per tool server, merged; the caller issues grants and appends `grant.mcpServer` after `definition.mcpServers`. */
  serverTools: { [server: string]: string[] };
  /** Every value of `definition`, harness, model, thinking, worktree and every hidden item, with its place. */
  provenance: ProvenanceEntry[];
  /** The layers read, in precedence order. */
  layers: PlaceSource[];
  version: ConfigVersion;
  /** The agent's name; set when one was given. */
  agentName?: string;
  /** What a person must know about the agent; set when one was given. */
  issues?: AgentIssue[];
};

export type ResolveOptions = {
  /** Global place file; default `~/.config/agents/place.md`; `null`: no global layer. */
  globalFile?: string | null;
  /** Look for a project file; default true. */
  project?: boolean;
  /** The agent the thread is, merged above the project and below the thread's deviations. */
  agent?: { ref: AgentRef; registry: AgentRegistry };
};

export type PlaceErrorCode = "not_found" | "invalid" | "unreadable";

/** A place file, role file or agent that is missing, invalid or unreadable; `issues` lists every problem, each naming its field. */
export class PlaceError extends Error {
  constructor(
    readonly code: PlaceErrorCode,
    readonly path: string,
    readonly issues: string[],
  ) {
    super(`Place ${path} ${code}: ${issues.join("; ")}`);
    this.name = "PlaceError";
  }
}
