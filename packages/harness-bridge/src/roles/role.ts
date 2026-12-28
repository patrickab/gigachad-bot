// Types of roles, the agent descriptions read from files: the loaded role, what a run of one takes and answers, and the
// errors of both.
import type {
  AgentDefinition,
  Awaitable,
  BuiltinTool,
  HarnessId,
  Json,
  JsonSchema,
  McpServer,
  ModelId,
  RunHooks,
  SessionId,
  SessionSummary,
  SessionVisibility,
  ThinkingLevel,
  TurnUsage,
} from "../contract";
import type { PlaceHide, ResolveOptions, ThreadDeviations } from "../places/types";
import type { ToolServer } from "../tools/types";

declare const handoffType: unique symbol;

/** `H`: the type of the handoff the role asks for, or `string` for a role without one. */
export type Role<H = unknown> = {
  readonly name: string;
  /** Absolute path of the role file. */
  readonly path: string;
  readonly defaults: { harness: HarnessId; model: ModelId; thinking?: ThinkingLevel };
  /** Whether a thread of this role should get a workspace of its own. */
  readonly worktree?: boolean;
  /** Category name to sentence. No run applies them. */
  readonly categoriesFindingsAdditional?: { readonly [name: string]: string };
  /** `handoffSchema !== null`. */
  readonly hasHandoff: boolean;
  /** Type-only: never present at runtime. */
  readonly [handoffType]?: H;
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
  readonly handoffSchema: JsonSchema | null;
  /** What each harness alone understands, as `AgentDefinition.extras`. */
  readonly harnessExtras: { readonly [harnessId: string]: Json };
  /** Context files for one harness only, read after `contextFiles`. */
  readonly harnessContextFiles?: { readonly [harnessId: string]: Role["contextFiles"] };
  /** Tool names per tool server. */
  readonly serverTools: { readonly [serverName: string]: readonly string[] };
  /** What the role hides of lower places. */
  readonly hide?: PlaceHide;
};

export type RoleRunInput = {
  workspace: string;
  task: string;
  briefing?: string;
  harness?: HarnessId;
  model?: ModelId;
  thinking?: ThinkingLevel;
  title?: string;
  /** `hidden` keeps the session out of the user's own ones. */
  visibility?: SessionVisibility;
  /** The running tool servers; each one that `serverTools` of the role or its places names must be among them. */
  toolServers?: readonly ToolServer[];
  hooks?: RunHooks;
  /** Gets what asking for a handoff after the turn cost: no turn's usage holds it. */
  onHandoffUsage?: (usage: TurnUsage) => Awaitable<void>;
  /** Absent: the role applies alone. Present: global and project files apply too; `harness`, `model` and `thinking` above win over `deviations`. */
  places?: ResolveOptions & {
    deviations?: ThreadDeviations;
    agent?: never;
  };
  /** The last word on the definition, which holds the access to the tool servers already. */
  adaptAgent?: (agent: AgentDefinition) => AgentDefinition;
};

export type RoleRun<H> = { session: SessionSummary; handoff: Promise<H> };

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

export type RoleRunErrorCode = "interrupted" | "failed" | "handoff_invalid";

/** Rejects `RoleRun.handoff` when the first turn does not complete with a valid handoff. */
export class RoleRunError extends Error {
  constructor(
    readonly code: RoleRunErrorCode,
    readonly session: SessionId,
    message: string,
  ) {
    super(message);
    this.name = "RoleRunError";
  }
}
