// The connector relay of the Pi service: one loopback HTTP server through which sessions reach every MCP server with a
// sign-in, so that no session holds or renews a login (contract `wave-agent-library-specification-237`).
// - `<relay>/<server name>` stands for the server in a session's `mcp.json`; the session's token in `Authorization`
//   opens that session's servers only, and only until the session's Pi process is gone (`close`, which also ends its
//   open streams). Anything else is 401 and forwards nothing
// - The login comes from `ConnectorCredentials.fetch` (`../connectorLogins.ts`), which also adds the server's own
//   headers. Only MCP's own headers pass in either direction: never the session's token to the server, never the
//   server's cookies or its sign-in challenge to Pi. Bodies pass as they come, so streams stay streams
// - Trap: Bun holds an answer's status and headers back until its first body chunk, so an event stream gets an SSE
//   comment ahead of the server's events: Pi would take a silent stream for one that never opened
// - Trap: a server's refusal of the login (401 or 403) must not reach Pi as such, or Pi asks for a sign-in of its own.
//   A JSON-RPC request gets one sentence as its JSON-RPC error, which Pi hands to the agent; anything else (a
//   notification, an event stream) gets it as a 403 without a challenge. A failed `fetch` (server unreachable, login
//   file unreadable): likewise, as a 502, after which Pi tries an event stream again
// - A 401 can also follow a renewal that failed for a passing reason, so the sentence does not say the login is gone
// - A stdio server needs no relay: its key joins the environment in the session's `mcp.json`. `hasReplacedKeys` says
//   when that copy is out of date. A login that cannot be read counts as unchanged: the running Pi keeps its key
// - It listens from the first http server with a sign-in on, so a service without one opens no port
// Created by `sessions.ts`, which opens one `ConnectorSession` per Pi process; `launch.ts` puts what `connect` answers
// into the session's `mcp.json`.
import { randomBytes } from "node:crypto";
import { isDeepStrictEqual } from "node:util";

import { EngineError, type McpServer } from "harness-bridge";

import { isPlainObject, parsedJson } from "../../values";
import type { ConnectorCredentials } from "../connectorLogins";

const LOOPBACK_HOST = "127.0.0.1";
const TOKEN_BYTES = 32;
const RELAYED_METHODS: ReadonlySet<string> = new Set(["POST", "GET", "DELETE"]);
const LOGIN_REFUSED_STATUSES: ReadonlySet<number> = new Set([401, 403]);
/** The first code JSON-RPC leaves to servers. */
const JSON_RPC_SERVER_ERROR = -32000;
/** The headers MCP's HTTP transport uses, besides those starting with `mcp-`. */
const PASSED_HEADERS: ReadonlySet<string> = new Set(["accept", "content-type", "last-event-id", "retry-after"]);
const MCP_HEADER_PREFIX = "mcp-";
const SSE_COMMENT = new TextEncoder().encode(":\n\n");

/** What one Pi process may reach; `close` it once that process is gone. */
export type ConnectorSession = {
  /** `server`, which has a `signIn`, as the session's `mcp.json` names it. */
  connect(server: McpServer): Promise<McpServer>;
  /** Whether a stdio server's key is no longer the one `connect` put into its environment; false when unreadable. */
  hasReplacedKeys(): Promise<boolean>;
  close(): void;
};

type OpenSession = { servers: Map<string, McpServer>; closing: AbortController };

export class ConnectorRelay {
  private readonly sessionsByToken = new Map<string, OpenSession>();
  private httpServer: ReturnType<typeof Bun.serve> | undefined;

  constructor(private readonly credentials: ConnectorCredentials) {}

  openSession(): ConnectorSession {
    const token = randomBytes(TOKEN_BYTES).toString("hex");
    const session: OpenSession = { servers: new Map(), closing: new AbortController() };
    this.sessionsByToken.set(token, session);
    const handedOutKeys: { server: McpServer; keys: Record<string, string> }[] = [];
    return {
      connect: async (server) => {
        if ("command" in server) {
          const keys = await this.credentials.environment(server);
          handedOutKeys.push({ server, keys });
          return { ...server, env: { ...server.env, ...keys } };
        }
        session.servers.set(server.name, server);
        return { ...server, url: `${this.listeningUrl()}/${server.name}`, headers: { Authorization: `Bearer ${token}` } };
      },
      hasReplacedKeys: async () => {
        const isReplaced = handedOutKeys.map(({ server, keys }) => this.isKeyReplaced(server, keys));
        return (await Promise.all(isReplaced)).includes(true);
      },
      close: () => {
        this.sessionsByToken.delete(token);
        session.closing.abort();
      },
    };
  }

  async close(): Promise<void> {
    await this.httpServer?.stop(true);
  }

  private async isKeyReplaced(server: McpServer, handedOut: Record<string, string>): Promise<boolean> {
    try {
      return !isDeepStrictEqual(await this.credentials.environment(server), handedOut);
    } catch (error) {
      console.error(`The login of the connector ${server.name} cannot be read: ${reasonOf(error)}`);
      return false;
    }
  }

  private listeningUrl(): string {
    // No idle timeout: a tool call and the server's own event stream may stay silent for as long as they like.
    this.httpServer ??= Bun.serve({
      hostname: LOOPBACK_HOST,
      port: 0,
      idleTimeout: 0,
      fetch: (request) => this.answer(request),
    });
    return `http://${LOOPBACK_HOST}:${this.httpServer.port}`;
  }

  private async answer(request: Request): Promise<Response> {
    const token = request.headers.get("Authorization")?.match(/^Bearer (\S+)$/)?.[1];
    const session = token === undefined ? undefined : this.sessionsByToken.get(token);
    const server = session?.servers.get(new URL(request.url).pathname.slice(1));
    if (session === undefined || server === undefined) return new Response("Unauthorized", { status: 401 });
    if (!RELAYED_METHODS.has(request.method)) return new Response("Method not allowed", { status: 405 });
    return this.relayed(request, server, AbortSignal.any([request.signal, session.closing.signal]));
  }

  private async relayed(request: Request, server: McpServer, signal: AbortSignal): Promise<Response> {
    const { method } = request;
    const body = method === "POST" ? await request.text() : undefined;
    let answer: Response;
    try {
      answer = await this.credentials.fetch(server, { method, headers: mcpHeaders(request.headers), body, signal });
    } catch (error) {
      if (!signal.aborted) console.error(`A request to the connector ${server.name} failed: ${reasonOf(error)}`);
      return failure(body, 502, `The connector "${server.name}" cannot be used right now.`);
    }
    if (LOGIN_REFUSED_STATUSES.has(answer.status)) {
      await answer.body?.cancel();
      const advice = "try again later, and if it still fails, its owner must sign in to it again";
      return failure(body, 403, `The connector "${server.name}" did not accept its login: ${advice}.`);
    }
    const isEventStream = answer.headers.get("content-type")?.startsWith("text/event-stream");
    const answerBody = isEventStream && answer.body !== null ? openedAtOnce(answer.body) : answer.body;
    return new Response(answerBody, { status: answer.status, headers: mcpHeaders(answer.headers) });
  }
}

/** `events` behind a comment line, which readers of events skip and which sends the answer's headers at once. */
function openedAtOnce(events: ReadableStream<Uint8Array>): ReadableStream<Uint8Array> {
  const commentFirst = new TransformStream<Uint8Array, Uint8Array>({
    start: (controller) => controller.enqueue(SSE_COMMENT),
  });
  return events.pipeThrough(commentFirst);
}

function mcpHeaders(headers: Headers): Headers {
  const passed = [...headers].filter(([name]) => PASSED_HEADERS.has(name) || name.startsWith(MCP_HEADER_PREFIX));
  return new Headers(passed);
}

/** `sentence` as the answer to the message in `body`: the error of a JSON-RPC request, else plain text with `status`. */
function failure(body: string | undefined, status: number, sentence: string): Response {
  const message = body === undefined ? undefined : parsedJson(body);
  const isRequest = isPlainObject(message) && message.method !== undefined && message.id !== undefined;
  if (!isRequest) return new Response(sentence, { status });
  return Response.json({ jsonrpc: "2.0", id: message.id, error: { code: JSON_RPC_SERVER_ERROR, message: sentence } });
}

/** An `EngineError`'s own message, else only the error's kind: a foreign text could quote the request. */
function reasonOf(error: unknown): string {
  if (error instanceof EngineError) return error.message;
  return error instanceof Error ? error.name : "unknown error";
}
