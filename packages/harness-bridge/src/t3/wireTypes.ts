// The t3 fork's payload fields the adapter reads, declared by hand: only those fields, in their encoded JSON form.
// Source of truth is the fork's `packages/contracts/src/orchestrationV2.ts` and `server.ts`; drift is caught by
// the tests against the real server, not by these types. Internal to `src/t3/`; never in an exported signature.
import type { Json, JsonSchema } from "harness-bridge";

export type T3RunStatus =
  | "preparing"
  | "queued"
  | "starting"
  | "running"
  | "waiting"
  | "completed"
  | "interrupted"
  | "failed"
  | "cancelled"
  | "rolled_back";

export type T3Run = {
  id: string;
  threadId: string;
  ordinal: number;
  userMessageId: string;
  status: T3RunStatus;
  /** The schema the run was sent with (`message.dispatch`'s `outputSchema`). */
  outputSchema?: JsonSchema;
  /**
   * The value the fork accepted against `outputSchema`; set by the event `run.output-submitted`. A later
   * `run.created` / `run.updated` payload may leave it out although it was set: those carry older copies of the run.
   */
  output?: { value: Json; submittedAt: string };
};

/** One record of `message.dispatch`'s `context`; the fork drops a record it cannot decode without an error. */
export type T3ContextRecord = { version: 1; contextId: string; label: string; kind: "gigachad-context"; payload: Json };

/** `message.dispatch`'s `context`: the records its text references. */
export type T3MessageContext = { version: 1; records: T3ContextRecord[] };

/** Payload of the fork's `run.output-submitted` event. */
export type T3RunOutputSubmitted = { runId: string; output: NonNullable<T3Run["output"]> };

/** One option of a model selection; the thinking level is the option with id `thinking`. */
export type T3ModelSelectionOption = { id: string; value: Json };

export type T3ModelSelection = { instanceId: string; model: string; options?: T3ModelSelectionOption[] };

export type T3Thread = {
  id: string;
  projectId: string;
  title: string;
  providerInstanceId: string;
  modelSelection: T3ModelSelection;
  worktreePath: string | null;
  /** As launched: `approval-required` marks a session created with `beforeTool` (`runHooks.ts`). */
  runtimeMode?: string;
  lineage: { parentThreadId: string | null };
  createdAt: string;
  updatedAt: string;
  archivedAt: string | null;
  pinnedAt?: string | null;
  activeProviderThreadId?: string | null;
};

/** The harness's side of a thread; `nativeId` is what the driver resumes by: Pi's session file, else a session id. */
export type T3ProviderThread = {
  id: string;
  appThreadId: string | null;
  nativeThreadRef: { driver: string; nativeId: string | null; strength: string } | null;
};

/** `orchestration.getThreadProjection` with `SUMMARY_FIELDS`, and the snapshot of `subscribeThread`. */
export type T3ThreadProjection = { thread: T3Thread; runs: T3Run[]; providerThreads: T3ProviderThread[] };
/** The projection's record fields a session summary is made of. */
export const SUMMARY_FIELDS = ["runs", "providerThreads"] as const;

/** One value of the `orchestration.subscribeThread` stream; kinds the adapter does not read are left open. */
export type T3ThreadStreamItem =
  | { kind: "snapshot"; snapshotSequence: number; projection: T3ThreadProjection }
  | { kind: "event"; sequence: number; event: { type: string; payload: unknown } }
  | { kind: "text-delta" | "synchronized" | "unknown-event" };

export type T3Project = { id: string; workspaceRoot: string };

/** `GET /api/orchestration/shell`, as far as the adapter reads it. */
export type T3ShellSnapshot = { projects: T3Project[] };

/** `role: "reasoning"` marks a reasoning control whose id is the agent's own. */
export type T3ModelOptionDescriptor = { id: string; type: string; role?: string; options?: { id: string }[] };

export type T3ProviderModel = {
  slug: string;
  name: string;
  capabilities: { optionDescriptors: T3ModelOptionDescriptor[] } | null;
};

/** One entry of `server.getConfig`'s `providers`: a provider instance. */
export type T3Provider = {
  instanceId: string;
  displayName?: string;
  enabled: boolean;
  installed: boolean;
  models: T3ProviderModel[];
};
