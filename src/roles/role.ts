// Role file types: the loaded `Role`, the per-run input, the run result and the two failure classes.
// Provides the shapes `loadRole` produces and `runRole` consumes (contract `role-files`); holds no behaviour but the
// error classes. `H`, the consumer's handoff type, is carried by a type-only member so `runRole` can infer it.
import type {
  BuiltinTool,
  ContextBlock,
  HarnessId,
  Json,
  JsonSchema,
  McpServer,
  ModelId,
  SessionId,
  SessionSummary,
  ThinkingLevel,
} from "../contract";

declare const handoffType: unique symbol;

export type Role<H = unknown> = {
  readonly name: string;
  /** Absolute path of the role file. */
  readonly path: string;
  readonly defaults: { harness: HarnessId; model: ModelId; thinking?: ThinkingLevel };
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
  readonly harnessExtras: { readonly [harnessId: string]: Json };
};

export type RoleRunInput = {
  workspace: string;
  task: string;
  briefing?: string;
  harness?: HarnessId;
  model?: ModelId;
  thinking?: ThinkingLevel;
  context?: ContextBlock[];
  title?: string;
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
