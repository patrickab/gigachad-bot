// The seam of gigachad's MCP tool server (contract gigachad-tool-server, "Seam types"): what every tool module
// (`processTools`, `webTools`, `secretTools`) gets from the server host, so modules and host are
// built apart. Types only; the host (`host.ts`) implements `ToolDeps`, tests fake it through
// `genai-host/test/support/toolServer.ts`.
// - A tool that keeps working after its call returned wakes through `deps.wake`, not `ToolContext.wake`, or hands its
//   agent context through `deps.injectContext` (contract engine-choice, "A background process that ended")
// - What a tool asks of the backend goes through `requestBackend`: the tool module names the route and its answer type,
//   nothing is added here. Secret values are not among it, they come from `secrets` only
// - A type change here is a contract change: every tool module and the host build against it
import type { InjectedContext, Json, SessionId } from "harness-bridge";
import type { Tool } from "harness-bridge/tools";
import type { BackendRequest } from "./backend.ts";

/** What a tool module gets; one instance per genai-host process. */
export type ToolDeps = {
  /** The workspace of the engine session; undefined for a session the engine does not know (a terminal Pi's). */
  sessionWorkspace(session: SessionId): Promise<string | undefined>;
  /** Whether the engine session only reads its workspace; false for a session the engine does not know (a terminal Pi's). */
  isReadOnlySession(session: SessionId): Promise<boolean>;
  /** `ToolServer.wake`: one line (1-500 chars, no line break) to the session's model. */
  wake(session: SessionId, line: string): Promise<void>;
  /** `Engine.injectContext`: context for the session's agent, never a user message; rejects as the engine does (`EngineError`). */
  injectContext(session: SessionId, context: InjectedContext): Promise<void>;
  /** The answer of the session's model to `request`, asked with its whole context beside its conversation (`Engine.btw`); rejects with the reason when it gave none. */
  askAside(session: SessionId, request: string): Promise<string>;
  /** The `cheap` tier's answer to a small chore, without any context (`gateway/cheapModel.ts`); rejects when it gave none. */
  askCheapModel(request: string): Promise<string>;
  /**
   * Show people a tool's output in the session's thread, never model context. For a session that is no gigachad thread
   * it is dropped, or rejects with `isThreadRequired`.
   */
  publishUiPart(part: PublishedUiPart, options?: { isThreadRequired: boolean }): Promise<void>;
  /** `ToolServer.status`: sets (`text` a string) or clears (`null`) a status line of the session's thread; throws before the server started. */
  status(session: SessionId, key: string, text: string | null): void;
  /** Show the user an error notice in the session's open thread; it fades, never joins the transcript or model context. */
  notifyError(session: SessionId, text: string): Promise<void>;
  secrets: SecretStore;
  /** The backend's internal routes but those of secrets; a refusal rejects with `BackendError`. */
  requestBackend: BackendRequest;
};

/** A UI-only part a tool publishes by itself, outside a call's result (so without a call id). */
export type PublishedUiPart = { session: SessionId; role: string; tool: string; at: string; content: Json };

export type SecretStore = {
  /** Open a request in the session's thread and wait for it; rejects for a session that is no gigachad thread. */
  request(session: SessionId, name: string, purpose: string, signal: AbortSignal): Promise<{ handle: string } | { declined: true }>;
  /** The allow-listed names `role` may use. */
  allowedNames(role: string): Promise<string[]>;
  /** The value of an allow-listed name (`^[A-Z_][A-Z0-9_]*$`) or of a request handle of this session; rejects with a message naming why. */
  resolve(session: SessionId, role: string, secret: string): Promise<string>;
};

/** Every tool module exports one: `processTools`, `webTools`, `secretTools`. */
export type ToolFactory = (deps: ToolDeps) => Tool[];
