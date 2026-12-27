// `PlaceLayer`: what one source (a place or role file, an agent, a thread's deviations) adds to a thread's setup.
import type { BuiltinTool, HarnessId, Json, McpServer, ModelId, ThinkingLevel } from "../contract";
import type { PlaceHide, PlaceSource } from "./types";

/** `path`: absolute for `role`, relative to the workspace for `workspace`. */
export type ContextFileRef = { root: "role"; path: string } | { root: "workspace"; path: string };

export type PlaceLayer = {
  source: PlaceSource;
  /** Absolute path of the role file this layer picks. */
  role?: string;
  harness?: HarnessId;
  model?: ModelId;
  thinking?: ThinkingLevel;
  worktree?: boolean;
  /** Never empty. */
  systemPrompt?: string;
  tools: BuiltinTool[];
  mcpServers: McpServer[];
  serverTools: { [server: string]: string[] };
  /** Only these tools of the named MCP server. */
  mcpTools?: { [mcpServer: string]: string[] };
  /** `path` is absolute. */
  skills: { name: string; path: string }[];
  contextFiles: ContextFileRef[];
  harnessContextFiles: { [harnessId: string]: ContextFileRef[] };
  harnessExtras: { [harnessId: string]: Json };
  /** `contextFiles`: absolute paths or `workspace:<relative path>`. */
  hide: PlaceHide;
};
