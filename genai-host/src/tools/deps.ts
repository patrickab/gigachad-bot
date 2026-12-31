/** What genai-host's tool server gives each tool module, and what a module gives back. */
import type { InjectedContext, Json, SessionId } from "harness-bridge";
import type { Tool, ToolResult } from "harness-bridge/tools";
import { BackendError, type BackendRequest } from "./backend.ts";
import type { Passkey } from "./passkeyAuthenticator.ts";

export type ToolDeps = {
  /** Undefined for a session the engine does not know (a terminal Pi's). */
  sessionWorkspace(session: SessionId): Promise<string | undefined>;
  /** Whether the session may only read its workspace; false for a session the engine does not know (a terminal Pi's). */
  isReadOnlySession(session: SessionId): Promise<boolean>;
  /** Sends one line (1-500 characters, no line break) to the session's model, also after the tool's call returned. */
  wake(session: SessionId, line: string): Promise<void>;
  /** Gives the session's agent context that is no user message, also after the tool's call returned; rejects with the engine's `EngineError`. */
  injectContext(session: SessionId, context: InjectedContext): Promise<void>;
  /** Asks the session's model with its whole context, beside its conversation; rejects with the reason when it gave no answer. */
  askAside(session: SessionId, request: string): Promise<string>;
  /** Asks the cheap model a small chore, without any context; rejects when it gave no answer. */
  askCheapModel(request: string): Promise<string>;
  /**
   * Shows people a tool's output in the session's thread, never the model. For a session that is no gigachad thread
   * it is dropped, or rejects with `isThreadRequired`.
   */
  publishUiPart(part: PublishedUiPart, options?: { isThreadRequired: boolean }): Promise<void>;
  /** Sets a status line of the session's thread, or clears it with `null`; throws before the server started. */
  status(session: SessionId, key: string, text: string | null): void;
  /** Shows the user a passing error notice in the session's open thread, never the model. */
  notifyError(session: SessionId, text: string): Promise<void>;
  secrets: SecretStore;
  /** Calls the backend's internal routes but those of secrets; a refusal rejects with `BackendError`. */
  requestBackend: BackendRequest;
  lifecycle: ToolLifecycle;
};

/** Hooks a tool factory registers while it is called; one that rejects is logged and stops neither the others nor the host. */
export type ToolLifecycle = {
  /** Runs once the tool server answers calls and a turn can start. */
  onStarted(hook: () => Promise<void>): void;
  /** Runs after the engine deleted `session`. */
  onSessionDeleted(hook: (session: SessionId) => Promise<void>): void;
  /** Runs when genai-host shuts down, which waits for it 3 s at most. */
  onClose(hook: () => Promise<void>): void;
};

/** A UI-only part a tool publishes by itself, outside a call's result. */
export type PublishedUiPart = { session: SessionId; role: string; tool: string; at: string; content: Json };

export type SecretStore = {
  /** Asks the user in the session's thread and waits for the answer; rejects for a session that is no gigachad thread. */
  request(session: SessionId, name: string, purpose: string, signal: AbortSignal): Promise<{ handle: string } | { declined: true }>;
  /** The allow-listed names `role` may use. */
  allowedNames(role: string): Promise<string[]>;
  /** The value of an allow-listed name or of a request handle of this session; rejects with a message naming why. */
  resolve(session: SessionId, role: string, secret: string): Promise<string>;
  /** The passkey for a page on `host`, once the user approved unless they always allow it; rejects when agents have none. */
  usePasskey(session: SessionId, host: string, purpose: string, signal: AbortSignal): Promise<{ passkey: Passkey } | { declined: true }>;
  /** Asks the user whether agents may register a passkey with the site of `host`. */
  requestPasskey(session: SessionId, host: string, purpose: string, signal: AbortSignal): Promise<{ handle: string } | { declined: true }>;
  /** Stores a new passkey in the vault the user chose when they answered `handle`. */
  storePasskey(session: SessionId, handle: string, passkey: Passkey): Promise<void>;
};

export type ToolFactory = (deps: ToolDeps) => Tool[];

export const refusal = (text: string): ToolResult => ({ text, isError: true });

/** The text `ask` answers; a refusal of the backend becomes the tool's error answer, anything else is thrown. */
export async function answerUnlessRefused(ask: () => Promise<string>): Promise<ToolResult> {
  try {
    return { text: await ask() };
  } catch (error) {
    if (error instanceof BackendError) return refusal(error.message);
    throw error;
  }
}

/** A tool only threads started in the app may get, never a Pi running in a terminal. */
export type AppThreadTool = Tool & { isForAppThreadsOnly: true };

export function isForAppThreadsOnly(tool: Tool): tool is AppThreadTool {
  return "isForAppThreadsOnly" in tool;
}
