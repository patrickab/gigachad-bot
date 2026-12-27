// Role file types: the loaded `Role`, the per-run input, the run result and the two failure classes.
// Provides the shapes `loadRole` produces and `runRole` consumes (contract `role-files`); holds no behaviour but the
// error classes. `H`, the consumer's handoff type, is carried by a type-only member so `runRole` can infer it.
// `serverTools` and `toolServers` amend the shapes per contract `tool-server`; a tool server is known only by its type.
// `harnessExtras` and `harnessContextFiles` split the `harness.<id>` blocks per contract `role-files-per-harness`.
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

export type Role<H = unknown> = {
  readonly name: string;
  /** Absolute path of the role file. */
  readonly path: string;
  readonly defaults: { harness: HarnessId; model: ModelId; thinking?: ThinkingLevel };
  /** The chain's nearest `worktree`; absent when no file of the chain sets it. */
  readonly worktree?: boolean;
  /** Category name to sentence, of all files of the chain; absent when none sets any. Read and checked only. */
  readonly categoriesFindingsAdditional?: { readonly [name: string]: string };
  /** `handoffSchema !== null`. */
  readonly hasHandoff: boolean;
  /** Type-only: never present at runtime. */
  readonly [handoffType]?: H;
  // The rest is read by `runRole` only; consumers do not rely on it.
  readonly systemPrompt: string;
  readonly tools: readonly BuiltinTool[];
  readonly mcpServers: readonly McpServer[];
  /** `path` is absolute; `name` is the directory's base name. */
  readonly skills: readonly { name: string; path: string }[];
  /** In the order of the file. */
  readonly contextFiles: readonly (
    | { root: "role"; path: string }
    | { root: "workspace"; path: string }
  )[];
  readonly handoffSchema: JsonSchema | null;
  /** Extras per harness, a block's `contextFiles` taken out; a harness whose block holds nothing else has no entry. */
  readonly harnessExtras: { readonly [harnessId: string]: Json };
  /** Each harness's own context files, in the order of the file, read after the global ones; absent means none. */
  readonly harnessContextFiles?: { readonly [harnessId: string]: Role["contextFiles"] };
  /** Tool names per tool server name, in the order of the file; `{}` when left out. */
  readonly serverTools: { readonly [serverName: string]: readonly string[] };
  /** What the role (its chain) hides of lower places; absent means nothing. */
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
  /** Of the session it creates, as at `createSession`: `hidden` keeps it out of the user's own sessions. */
  visibility?: SessionVisibility;
  /** The consumer's running tool servers; each server a role's `serverTools` names must be among them. */
  toolServers?: readonly ToolServer[];
  /** Run hooks registered with the session at `createSession` (`beforeTool` can only be given there). */
  hooks?: RunHooks;
  /** Gets what a handoff asked after the turn cost (`awaitHandoff`): no turn's usage holds it. */
  onHandoffUsage?: (usage: TurnUsage) => Awaitable<void>;
  /** Absent: only the role layer applies. Present: global and project layers apply too, `harness`/`model`/`thinking` above win over `deviations`. */
  places?: ResolveOptions & {
    deviations?: ThreadDeviations;
    /** Refused: `runRole` applies no agent. */
    agent?: never;
  };
  /** Changes the definition the role (and its places) resolved to, tool server grants included, right before `createSession`. */
  adaptAgent?: (agent: AgentDefinition) => AgentDefinition;
};

export type RoleRun<H> = { session: SessionSummary; handoff: Promise<H> };

export type RoleErrorCode = "not_found" | "invalid";

/** A role file that is missing or invalid; `issues` lists every problem, each naming its field. */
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
