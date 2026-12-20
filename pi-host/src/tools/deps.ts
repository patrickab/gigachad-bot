// The seam of gigachad's MCP tool server (contract gigachad-tool-server, "Seam types"): what every tool module
// (`processTools`, `webTools`, `intercomTools`, `secretTools`) gets from the server host, so modules and host are
// built apart. Types only; the host (`pi-host/src/engine/`) implements `ToolDeps`, tests fake it through
// `pi-host/test/support/toolServer.ts`.
// - A tool that keeps working after its call returned wakes through `deps.wake`, not `ToolContext.wake`
// - A type change here is a contract change: every tool module and the host build against it
import type { Json, SessionId } from "harness-bridge";
import type { Tool } from "harness-bridge/tools";

/** What a tool module gets; one instance per pi-host process. */
export type ToolDeps = {
  /** The workspace of the engine session; undefined for a session the engine does not know (a terminal Pi's). */
  sessionWorkspace(session: SessionId): Promise<string | undefined>;
  /** The engine's sessions, not archived, newest first. */
  listSessions(): Promise<KnownSession[]>;
  /** `ToolServer.wake`: one line (1-500 chars, no line break) to the session's model. */
  wake(session: SessionId, line: string): Promise<void>;
  /** `ToolServer.status`: sets (`text` a string) or clears (`null`) a status line of the session's thread; throws before the server started. */
  status(session: SessionId, key: string, text: string | null): void;
  /** Long output for people outside a tool result (e.g. a process's last lines when it exits); never model context. */
  publishUiOnly(part: { session: SessionId; role: string; tool: string; content: Json }): Promise<void>;
  secrets: SecretStore;
};

export type KnownSession = { session: SessionId; title: string | null; workspace: string; status: "idle" | "running" | "failed" };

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
