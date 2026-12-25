// The seam of gigachad's MCP tool server (contract gigachad-tool-server, "Seam types"): what every tool module
// (`processTools`, `webTools`, `intercomTools`, `secretTools`) gets from the server host, so modules and host are
// built apart. Types only; the host (`genai-host/src/engine/`) implements `ToolDeps`, tests fake it through
// `genai-host/test/support/toolServer.ts`.
// - A tool that keeps working after its call returned wakes through `deps.wake`, not `ToolContext.wake`, or hands its
//   agent context through `deps.injectContext` (contract engine-choice, "A background process that ended")
// - A type change here is a contract change: every tool module and the host build against it
import type { InjectedContext, Json, SessionId } from "harness-bridge";
import type { Tool } from "harness-bridge/tools";

/** What a tool module gets; one instance per genai-host process. */
export type ToolDeps = {
  /** The workspace of the engine session; undefined for a session the engine does not know (a terminal Pi's). */
  sessionWorkspace(session: SessionId): Promise<string | undefined>;
  /** Whether the engine session only reads its workspace; false for a session the engine does not know (a terminal Pi's). */
  isReadOnlySession(session: SessionId): Promise<boolean>;
  /** The engine's sessions, not archived, newest first. */
  listSessions(): Promise<KnownSession[]>;
  /** `ToolServer.wake`: one line (1-500 chars, no line break) to the session's model. */
  wake(session: SessionId, line: string): Promise<void>;
  /** `Engine.injectContext`: context for the session's agent, never a user message; rejects as the engine does (`EngineError`). */
  injectContext(session: SessionId, context: InjectedContext): Promise<void>;
  /** Show people a tool's output in the session's thread, never model context; dropped for a session that is no gigachad thread. */
  publishUiPart(part: PublishedUiPart): Promise<void>;
  /** `ToolServer.status`: sets (`text` a string) or clears (`null`) a status line of the session's thread; throws before the server started. */
  status(session: SessionId, key: string, text: string | null): void;
  /** Show the user an error notice in the session's open thread; it fades, never joins the transcript or model context. */
  notifyError(session: SessionId, text: string): Promise<void>;
  secrets: SecretStore;
  widgets: WidgetStore;
  plugins: PluginStore;
  workspaces: WorkspaceActions;
  /** Reserve a place on one of the user's machines; a refusal rejects with `BackendError`. */
  requestRunner(request: RunnerRequest, signal: AbortSignal): Promise<Runner>;
};

/** What a job needs, as the backend's `lib/machines.py` reads it; `machine` names one instead of the best. */
export type RunnerRequest = { task: "ci" | "cpu" | "gpu"; cores?: number; memory_gb?: number; vram_gb?: number; machine?: string };

/** The reserved `screen` session on a machine; `ssh` is null for the machine gigachad runs on. */
export type Runner = {
  machine: string;
  ssh: string | null;
  session: string;
  cores: number;
  gpu: { index: number; name: string; memory_free_mb: number } | null;
  idle_seconds: number;
};

/** A plugin of a project with its actions; `error` says why they cannot be listed. */
export type WorkspacePlugin = {
  plugin: string;
  title: string;
  description: string;
  actions: { name: string; signature: string; description: string }[];
  error: string | null;
};

export type PluginCall = { workspace: string; plugin: string; action: string; input: { [key: string]: unknown } };

/** The plugins of the project a workspace belongs to; a refusal rejects with `BackendError`. */
export type PluginStore = {
  list(workspace: string): Promise<WorkspacePlugin[]>;
  call(call: PluginCall, signal: AbortSignal): Promise<unknown>;
};

/** What a review of the session's work starts with.
 * - `afterMerge`: the agent's notes for its turn after the merge, "" for none
 * - `newWorktree`: that turn goes on in a fresh worktree; else it reports from the repository's main checkout
 * - `changelog`: describes the merge, "" for none */
export type ReviewRequest = { brief: string; afterMerge: string; newWorktree: boolean; changelog: string };

/** Review and merge of the workspace the session's thread works in, and its way back into a worktree; a refusal rejects with `BackendError`. */
export type WorkspaceActions = {
  /** Start a review, whose approval leads to the merge; its `number` since the user last had a say, of `limit` allowed. */
  review(session: SessionId, request: ReviewRequest): Promise<{ number: number; limit: number }>;
  /** Merge without review and gates once the session's running turn ended. */
  mergeNow(session: SessionId, changelog: string): Promise<void>;
  /** Hold the merge that is to follow by itself: a scheduled one, or the one after a review under way. */
  holdMerge(session: SessionId): Promise<void>;
  /** Lift the hold while the review runs: the merge follows its approval again. */
  resumeMerge(session: SessionId): Promise<void>;
  /** Have a session that only reads the main checkout woken in a worktree with `task` once its turn ended; a second call replaces the task. */
  requestWorktree(session: SessionId, task: string): Promise<void>;
  /** Start the workspace's app preview when `url` is its address, and wait until it answers; `error` says why it failed. */
  openPreview(session: SessionId, url: string, signal: AbortSignal): Promise<{ error: string | null }>;
};

/** One version of a page `show_widget` shows; `widget` is its id in the thread. */
export type Widget = { widget: string; title: string; html: string };

export type WidgetStore = {
  /** Store a new version and show it in the thread; rejects for a session that is no gigachad thread. */
  save(session: SessionId, widget: Widget): Promise<void>;
  /** The newest version, undefined when the thread has no such widget. */
  read(session: SessionId, widget: string): Promise<Widget | undefined>;
};

/** A UI-only part a tool publishes by itself, outside a call's result (so without a call id). */
export type PublishedUiPart = { session: SessionId; role: string; tool: string; at: string; content: Json };

export type KnownSession = {
  session: SessionId;
  title: string | null;
  workspace: string;
  status: "idle" | "running" | "failed";
  /** ISO time of the last change. */
  updatedAt: string;
};

export type SecretStore = {
  /** Open a request in the session's thread and wait for it; rejects for a session that is no gigachad thread. */
  request(session: SessionId, name: string, purpose: string, signal: AbortSignal): Promise<{ handle: string } | { declined: true }>;
  /** The allow-listed names `role` may use. */
  allowedNames(role: string): Promise<string[]>;
  /** The value of an allow-listed name (`^[A-Z_][A-Z0-9_]*$`) or of a request handle of this session; rejects with a message naming why. */
  resolve(session: SessionId, role: string, secret: string): Promise<string>;
};

/** Every tool module exports one: `processTools`, `webTools`, `intercomTools`, `secretTools`. */
export type ToolFactory = (deps: ToolDeps) => Tool[];
