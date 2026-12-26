// Public types and `PlaceError` of contract `places`: place layers, thread deviations, the resolved place with its provenance.
// Holds shapes only (no `resolvePlace`, which lives in `resolvePlace.ts`); exported whole from the package entry.
// The place `agent`, its option and its issues are contract `agent-definition`, whose data is `agents/types.ts`.
import type { AgentId, AgentIssue, AgentRef, AgentRegistry } from "../agents/types";
import type { AgentDefinition, BuiltinTool, HarnessId, Json, McpServer, ModelId, ThinkingLevel } from "../contract";

/** In precedence order, lowest first. */
export type PlaceName = "global" | "role" | "project" | "agent" | "thread";
export type PlaceSource =
  | { place: "global"; path: string }
  | { place: "role"; path: string; name: string }
  /** `path`: absolute path in the checkout; `commit`: the default branch commit read. */
  | { place: "project"; path: string; commit: string }
  /** The agent the thread is, at the version read; null for an agent read live. */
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

/** A thread's own deviations; paths absolute, same merge rules as a file layer. */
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
  /** Only these tools of the named MCP server, by their own MCP names; of several layers naming a server the highest wins. */
  mcpTools?: { [mcpServer: string]: string[] };
  skills?: string[];
  contextFiles?: string[];
  harnessBlocks?: { [harnessId: string]: { contextFiles?: string[]; extras?: { [key: string]: Json } } };
  hide?: PlaceHide;
};

/** Opaque; compare with === only. Deterministic hash of the committed layers. */
export type ConfigVersion = string & { readonly __configVersion: unique symbol };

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
  /** Nearest wins, `false` when no layer sets it: whether the caller should start the thread in a workspace of its own. */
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

/** A place file or role file a place needs that is missing, invalid or unreadable; `issues` lists every problem, each naming its field. */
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
