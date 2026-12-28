// Types of the tool server kit (`harness-bridge/tools`): one MCP server over HTTP that serves a consumer's tools to
// every thread of every harness, each thread through its own bearer token.
// Built on the engine contract (`src/contract.ts`) and, as a type, the message pools (`src/messagePools/types.ts`):
// nothing of an engine adapter is imported here or by the kit.
// `createToolServer` (src/tools/toolServer.ts) produces a `RunningToolServer`, a `ToolServer` that also knows its tools and grants; `runRole` (src/roles/runRole.ts) issues and
// binds its grants for a role's `serverTools`.
// Status lines and notices of a tool (contract `thread-features`) never reach an engine transcript: the kit hands them
// to the consumer as the same neutral items, with origin `{ kind: "toolServer", server: <name> }`.
import type { Engine, InjectedContext, Json, JsonSchema, McpServer, Notice, SessionId, StatusLine } from "../contract";
import type { MessagePools } from "../messagePools/types";

export type ToolServerOptions = {
  /** Name of the MCP entry in a thread's definition, and the server name a role file's `serverTools` uses. */
  name: string;
  /** Wakes the sessions this server holds bound tokens for. */
  engine: Pick<Engine, "getSession" | "harnesses" | "injectContext" | "send">;
  /** Every tool the server can serve; a token sees only the ones it names. */
  tools: readonly Tool[];
  /** Loopback port to listen on; left out: a free one. */
  port?: number;
  /** Tokens of clients harness-bridge did not start (a terminal Pi), from the consumer's configuration. */
  fixedTokens?: readonly FixedToken[];
  /** JSON file keeping the bound tokens across restarts of the consumer; left out: memory only. */
  statePath?: string;
  /** How often a running call reports progress to its client, which else gives up on it; default 15 s. */
  progressIntervalMs?: number;
  /** Gets every status line and notice a tool sets or raises, of every session. */
  onThreadItem?(part: ThreadItemPart): void;
  /** Pools whose messages this server delivers to sessions; they belong to this server alone. */
  messagePools?: MessagePools;
};

export type FixedToken = { token: string; role: string; tools: readonly string[] };

export type Tool = {
  /** Unique in the server. */
  name: string;
  description: string;
  /** A JSON Schema of type `object`; listed to the harness, not checked by the kit. */
  inputSchema: JsonSchema;
  /** What the thread `session`, of role `role`, is listed instead of `description` and `inputSchema`; `session` undefined for a fixed token. */
  listingFor?(role: string, session: SessionId | undefined): ToolListing | Promise<ToolListing>;
  /**
   * The calls one thread makes of the tools marked so run one after another, in the order its client numbered them,
   * although they arrive in any order (./callOrder.ts).
   */
  inOrder?: boolean;
  call(input: { [key: string]: Json }, context: ToolContext): Promise<ToolResult>;
};

export type ToolListing = Pick<Tool, "description" | "inputSchema">;

export type ToolContext = {
  /** Issued token: the engine session it is bound to. Fixed token: the id the caller named. */
  session: SessionId;
  role: string;
  /** Aborts when the caller cancels the call, its HTTP request ends before the result, or the server closes. */
  signal: AbortSignal;
  /** `server.wake(session, line)`; stays usable after `call` returned (a tool that waits for something in the background). */
  wake(line: string): Promise<void>;
  /** `server.status(session, key, text)`; `text: null` clears the line. */
  status(key: string, text: string | null): void;
  /** `server.notice(session, notice)`. */
  notice(notice: Omit<Notice, "origin">): void;
};

export type ToolResult = {
  /** What the model gets. */
  text: string;
  isError?: boolean;
  /** Images the model gets after `text`, as MCP image content. */
  images?: ToolImage[];
  /** Data for the calling program, as MCP structured content. Some harnesses give it to their model instead of `text`. */
  structured?: { [key: string]: Json };
};

export type ToolImage = {
  /** Base64 without a data: prefix. */
  data: string;
  mimeType: string;
};

export type ThreadItemPart = {
  session: SessionId;
  /** When the tool set or raised it, ISO 8601. */
  at: string;
  item: ({ type: "status" } & StatusLine) | ({ type: "notice" } & Notice);
};

/**
 * A wake whose agent gets more than the line its user sees: `text` whole, `summary` a wake line. `react: false` starts
 * no turn on an idle session, unless its harness cannot take context while idle.
 */
export type WakeContext = Pick<InjectedContext, "text" | "summary" | "react">;

export interface ToolServer {
  readonly name: string;
  /** `http://127.0.0.1:<port>` */
  readonly url: string;
  /** A new token for one thread, naming the tools it may list and call; it resolves nothing until bound. */
  issue(grant: { role: string; tools: readonly string[] }): ToolGrant;
  /** Drops every token bound to `session`; a session without one: no-op. */
  revoke(session: SessionId): Promise<void>;
  /** `wake`: a line of 1 to 500 characters is text and summary at once and asks for a reaction. */
  wake(session: SessionId, wake: string | WakeContext): Promise<void>;
  /** Sets (`text` a string) or clears (`null`) a status line of `session`, e.g. for background work after a call. */
  status(session: SessionId, key: string, text: string | null): void;
  notice(session: SessionId, notice: Omit<Notice, "origin">): void;
  /** Stops listening, ends open event streams and running calls (their `signal` aborts); idempotent. Bound tokens stay in `statePath`. */
  close(): Promise<void>;
}

/** Apart from `ToolServer`, which may be a handle on another process: only the process that runs the server can answer for its tools and bound grants. */
export interface RunningToolServer extends ToolServer {
  /** Every tool the server can serve, as a grant may name them. */
  readonly toolNames: readonly string[];
  /** The grant last bound to `session`, also before a restart with `statePath`; undefined when none is bound any more. */
  latestGrant(session: SessionId): BoundGrant | undefined;
}

export type BoundGrant = {
  readonly role: string;
  readonly tools: readonly string[];
  /** The entry of the grant's `ToolGrant`, at the server's present port. */
  readonly mcpServer: McpServer;
};

export type ToolGrant = {
  /** The thread's one MCP entry: `{ name: <server.name>, url: "<server.url>/mcp", headers: { Authorization: "Bearer <token>" } }`. */
  readonly mcpServer: McpServer;
  /** From now on the token resolves to `session` and the grant's role and tools. */
  bind(session: SessionId): Promise<void>;
  /** Drops the token, bound or not; idempotent. */
  revoke(): Promise<void>;
};
