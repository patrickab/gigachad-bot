// `PlaceLayer`: one place file's (or the agent's or thread deviations') contribution with every path resolved (contract `places-internals`).
// Internal to `src/places/`: the shape `layerFile.ts` produces and `merge.ts` consumes; not exported from the package entry.
// A `Role` and a role-place layer hold the same fields under the same names (`defaults.*` flat on the layer).
import type { BuiltinTool, HarnessId, Json, McpServer, ModelId, ThinkingLevel } from "../contract";
import type { PlaceHide, PlaceSource } from "./types";

/** The element type of `Role["contextFiles"]`. */
export type ContextFileRef = { root: "role"; path: string } | { root: "workspace"; path: string };

export type PlaceLayer = {
  source: PlaceSource;
  /** Absolute path of the role file this layer picks (place files, deviations). */
  role?: string;
  harness?: HarnessId;
  model?: ModelId;
  thinking?: ThinkingLevel;
  /** Top-level `worktree`, not under `defaults`; absent: not set. */
  worktree?: boolean;
  /** Absent: not set (an empty body). */
  systemPrompt?: string;
  tools: BuiltinTool[];
  mcpServers: McpServer[];
  serverTools: { [server: string]: string[] };
  /** As `ThreadDeviations.mcpTools`; no place or role file sets it. */
  mcpTools?: { [mcpServer: string]: string[] };
  /** `path` absolute, `name` the folder's base name. */
  skills: { name: string; path: string }[];
  /** `role` paths absolute, `workspace` paths relative to the workspace. */
  contextFiles: ContextFileRef[];
  harnessContextFiles: { [harnessId: string]: ContextFileRef[] };
  /** As `Role.harnessExtras`: a block's remaining keys as written, a harness without any has no entry. */
  harnessExtras: { [harnessId: string]: Json };
  /** Resolved: `contextFiles` entries are absolute paths or `workspace:<relative path>`; everything else as written. */
  hide: PlaceHide;
};
