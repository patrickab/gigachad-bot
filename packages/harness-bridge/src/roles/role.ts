// Types of roles, the agent descriptions read from files: the loaded role, what a run of one takes and answers, and the
// error of a role file.
import type {
  AgentDefinition,
  BuiltinTool,
  HarnessId,
  Json,
  McpServer,
  ModelId,
  RunHooks,
  SessionSummary,
  SessionVisibility,
  ThinkingLevel,
  TurnResult,
} from "../contract";
import type { PlaceHide } from "../places/types";
import type { ToolServer } from "../tools/types";

export type Role = {
  readonly name: string;
  /** Absolute path of the role file. */
  readonly path: string;
  /** What a run without settings of its own uses; a run that finds no harness or model in either rejects. */
  readonly defaults: { harness?: HarnessId; model?: ModelId; thinking?: ThinkingLevel };
  /** Whether a thread of this role should get a workspace of its own. */
  readonly worktree?: boolean;
  /** Category name to sentence. No run applies them. */
  readonly categoriesFindingsAdditional?: { readonly [name: string]: string };
  readonly systemPrompt: string;
  readonly tools: readonly BuiltinTool[];
  readonly mcpServers: readonly McpServer[];
  /** `path` is absolute. */
  readonly skills: readonly { name: string; path: string }[];
  /** `path`: absolute for `role`, relative to the workspace for `workspace`. */
  readonly contextFiles: readonly (
    | { root: "role"; path: string }
    | { root: "workspace"; path: string }
  )[];
  /** What each harness alone understands, as `AgentDefinition.extras`. */
  readonly harnessExtras: { readonly [harnessId: string]: Json };
  /** Context files for one harness only, read after `contextFiles`. */
  readonly harnessContextFiles?: { readonly [harnessId: string]: Role["contextFiles"] };
  /** Tool names per tool server. */
  readonly serverTools: { readonly [serverName: string]: readonly string[] };
  /** What the role hides of lower places. */
  readonly hide?: PlaceHide;
};

/** What a run needs of a tool server: its grants. */
export type GrantingToolServer = Pick<ToolServer, "name" | "issue">;

export type RoleRunInput = {
  workspace: string;
  task: string;
  harness?: HarnessId;
  model?: ModelId;
  thinking?: ThinkingLevel;
  title?: string;
  /** `hidden` keeps the session out of the user's own ones. */
  visibility?: SessionVisibility;
  /** The running tool servers; each one that `serverTools` of the role names must be among them. */
  toolServers?: readonly GrantingToolServer[];
  hooks?: RunHooks;
  /** The last word on the definition, which holds the access to the tool servers already. */
  adaptAgent?: (agent: AgentDefinition) => AgentDefinition;
};

/** `handoff` settles when the first turn ended, however it ended, with what `Engine.awaitTurn` answers for it. */
export type RoleRun<Handoff = TurnResult> = { session: SessionSummary; handoff: Promise<Handoff> };

export type RoleErrorCode = "not_found" | "invalid";

/** `issues` lists every problem of the file, each naming its field. */
export class RoleError extends Error {
  constructor(
    readonly code: RoleErrorCode,
    readonly path: string,
    readonly issues: string[],
  ) {
    super(`Role file ${path} ${code}: ${issues.join("; ")}`);
    this.name = "RoleError";
  }
}
