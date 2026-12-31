// Types of the subagents (`harness-bridge/subagents`): hidden sessions a session starts for one task each, which report
// back to it.
import type { AgentDefinition, HarnessId, ModelId, SessionId, ThinkingLevel } from "../contract";

export type SubagentId = string & { readonly __brand: "SubagentId" };
export type SubagentState = "queued" | "running" | "completed" | "failed" | "cancelled";

/** What the host decides about a run; stored, so a restart goes on with the same. */
export type SubagentRun = {
  agent: AgentDefinition;
  harness: HarnessId;
  model: ModelId;
  thinking?: ThinkingLevel;
  workspace: string;
  /** Whether nothing it does may change a file, as for the subagent of a read-only session. */
  isReadOnly: boolean;
};

export type NewSubagent = { parent: SessionId; title: string; task: string; run: SubagentRun };

export type Subagent = {
  id: SubagentId;
  /** The session that started it and gets its report. */
  parent: SessionId;
  title: string;
  task: string;
  model: ModelId;
  state: SubagentState;
  /** Set once its session exists. */
  session?: SessionId;
  /** Why it failed. */
  error?: string;
  /** Absolute path of the whole report; set for a completed one. */
  reportPath?: string;
  /** ISO 8601. */
  createdAt: string;
  endedAt?: string;
};

export interface Subagents {
  /** Stores the subagent and answers at once; it runs as soon as its parent has fewer than the limit running. */
  start(subagent: NewSubagent): Subagent;
  /** The subagents of `parent`, oldest first, ended ones included. */
  list(parent: SessionId): Subagent[];
  find(id: SubagentId): Subagent | undefined;
  /** Sessions with a subagent that is queued or running, ended but not reported yet, or cancelled with its turn not ended yet. */
  busyParents(): SessionId[];
  /**
   * The report text of an ended subagent, for a caller that waits instead of being told. `undefined` when `signal` aborts
   * first: the report then reaches the parent as any other.
   */
  waitForReport(id: SubagentId, signal: AbortSignal): Promise<string | undefined>;
  /** Ends a queued or running subagent, whose turn is then stopped, repeated until it ended; its parent is told unless `isSilent`. An ended one stays as it is. */
  cancel(id: SubagentId, options?: { isSilent?: boolean }): Promise<void>;
  /** Cancels all subagents of a session that is put away, without telling it. */
  cancelAll(parent: SessionId): Promise<void>;
  /** Cancels all subagents of a deleted session and removes them with their sessions and reports, repeated until it is done. */
  forgetAll(parent: SessionId): Promise<void>;
  /** Stops following the runs, which go on in the engine; the next opening picks them up. Idempotent. */
  close(): Promise<void>;
}
