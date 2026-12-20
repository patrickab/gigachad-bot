/**
 * Engine bridge: serves harness-bridge's `Engine` (the t3 engine) to the backend over HTTP and WS.
 *
 * - Consumes: harness-bridge (`connectT3`, contract engine-contract), `GIGACHAD_T3_URL` and the service token file
 *   `GIGACHAD_T3_TOKEN_FILE` (contract engine-host-api)
 * - Provides: `POST /engine/call`, `GET /engine/images/{imageId}`, `WS /engine/events` (contract engine-host-api);
 *   `server.ts` mounts them behind the full token and the Origin check
 *
 * The only gigachad code that imports harness-bridge. Calls pass through unreshaped apart from the contract's JSON
 * forms: base64 image data in, `ReadonlySet` out as an array, `undefined` out as `null`. The engine connects on first
 * use and again after it failed `unavailable`. Methods of the contract that the pinned harness-bridge lacks fail
 * `unsupported` with their capability, as an engine without that capability would; they pass through once it has them.
 * `createSession`'s `role` becomes the agent definition (`roleDefinition.ts`, contract role-files); `role: null` the
 * empty one. An error body carries `capability`, `field` and `harness` when the `EngineError` has them.
 *
 * Tool server (contract gigachad-tool-server, "Threads get their tools"): once `serveTools` named pi-host's tool server,
 * `createSession` with a role listing `serverTools` issues the thread's grant, binds it to the new session or revokes
 * it when `createSession` fails; `deleteSession` revokes the thread's token. `connection` is this bridge's lazy connection
 * as an `Engine` for the tool server and its tools: no second connection.
 */
import type { Server, ServerWebSocket, WebSocketHandler } from "bun";
import { readFile } from "node:fs/promises";
import { EngineError, type AgentDefinition, type Capability, type Engine, type ErrorCode, type HarnessId, type SessionId, type SessionSummary } from "harness-bridge";
import { connectT3 } from "harness-bridge/t3";
import type { ToolServer } from "harness-bridge/tools";
import { stateDir } from "../auth.ts";
import { isRecord } from "../json.ts";
import { roleDefinition, ROLES_DIRECTORY, type RoleDefinition } from "./roleDefinition.ts";

const ENGINE_URL = process.env.GIGACHAD_T3_URL ?? "http://127.0.0.1:8310";
const ENGINE_TOKEN_PATH = process.env.GIGACHAD_T3_TOKEN_FILE ?? `${stateDir}/t3-engine.token`;

/** Engine methods served by `POST /engine/call`: all but `events`, `image` and `close`, which have their own routes. */
const CALLABLE_METHODS = new Set([
  "harnesses", "usage", "createSession", "getSession", "list", "search", "archive", "pin", "importNative", "send",
  "interrupt", "awaitTurn", "transcript", "contextUsage", "checkpoints", "rewind", "fork", "diff", "browser",
  "answerSecret", "setModel", "commands", "runCommand", "pendingDialogs", "answerDialog", "deleteSession",
]);

/** The capability of each contract method the pinned harness-bridge may not have yet (its `Capability` lacks them). */
const LATER_METHOD_CAPABILITIES: Record<string, string> = {
  setModel: "modelSwitch",
  commands: "commands",
  runCommand: "commands",
  pendingDialogs: "dialogs",
  answerDialog: "dialogs",
  deleteSession: "delete",
};

/** The definition `role: null` stands for. */
const EMPTY_DEFINITION: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

const STATUS_BY_CODE: Record<ErrorCode, number> = {
  invalid_input: 400,
  not_found: 404,
  conflict: 409,
  unsupported: 409,
  cursor_expired: 410,
  unavailable: 503,
  // pi-host's own engine token is wrong: a server fault, not the caller's.
  unauthorized: 502,
};

const IMAGE_PATH = /^\/engine\/images\/([^/]+)$/;
export const EVENTS_PATH = "/engine/events";

type EventScope = Parameters<Engine["events"]>[0];
type EventCursor = Parameters<Engine["events"]>[1];

/** The data of one `/engine/events` socket; `stop` ends its engine iteration. */
export type EngineSocketData = { engineEvents: { scope: EventScope; from: EventCursor; stop?: () => void; isClosed: boolean } };

/** A server whose socket data may be an engine socket's; `isEngineSocket` tells its sockets apart. */
type SocketUpgrader = Pick<Server<EngineSocketData>, "upgrade">;

export type EngineBridge = {
  /** Answer `/engine/call` and `/engine/images/*`, undefined for any other path. */
  handle(request: Request, url: URL): Promise<Response | undefined>;
  /** Upgrade an `/engine/events` request; undefined once upgraded. */
  upgrade(request: Request, url: URL, server: SocketUpgrader): Response | undefined;
  websocket: Pick<WebSocketHandler<EngineSocketData>, "open" | "close">;
  /**
   * The bridge's connection as an `Engine`: each call connects on first use and reconnects after `unavailable`.
   * Only the methods of `POST /engine/call` and `image`; `events`, `capabilities` and `close` are absent.
   */
  connection: Engine;
  /** Issue, bind and revoke threads' tool grants on `server` from now on. */
  serveTools(server: ToolServer): void;
  close(): Promise<void>;
};

/** Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used. */
export async function connectEngine(): Promise<Engine> {
  let token: string;
  try {
    token = (await readFile(ENGINE_TOKEN_PATH, "utf8")).trim();
  } catch (error) {
    throw new EngineError("unavailable", `engine token file ${ENGINE_TOKEN_PATH} is unreadable: ${String(error)}`);
  }
  return connectT3({ url: ENGINE_URL, token });
}

export function isEngineSocket(data: unknown): data is EngineSocketData {
  return isRecord(data) && "engineEvents" in data;
}

/**
 * A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read
 * from `rolesDirectory`.
 */
export function createEngineBridge(connect: () => Promise<Engine> = connectEngine, rolesDirectory = ROLES_DIRECTORY): EngineBridge {
  let connection: Promise<Engine> | undefined;
  let toolServer: ToolServer | undefined;

  function engine(): Promise<Engine> {
    connection ??= connect();
    return connection;
  }

  /** Forget the connection after an `unavailable`, so the next use reconnects. */
  function noteFailure(error: unknown): void {
    if (!(error instanceof EngineError) || error.code !== "unavailable" || !connection) return;
    const failed = connection;
    connection = undefined;
    void failed.then((stale) => stale.close()).catch(() => undefined);
  }

  async function answering(produce: () => Promise<Response>): Promise<Response> {
    try {
      return await produce();
    } catch (error) {
      noteFailure(error);
      if (!(error instanceof EngineError)) throw error;
      return errorResponse(error);
    }
  }

  async function call(request: Request): Promise<Response> {
    const { method, args } = parseCall(await readJson(request));
    const result = method === "createSession" ? await createSession(args) : await callEngine(method, args);
    return new Response(encodeJson({ result: result ?? null }), { headers: { "content-type": "application/json" } });
  }

  async function callEngine(method: string, args: unknown[]): Promise<unknown> {
    const result = await invoke(await engine(), method, decodeArguments(method, args));
    if (method === "deleteSession") await toolServer?.revoke(args[0] as SessionId);
    return result;
  }

  /** `createSession` with the role's definition; its tool grant is bound to the new session, revoked on failure. */
  async function createSession(args: unknown[]): Promise<unknown> {
    const { input, grant } = await definedSession(args[0], rolesDirectory, toolServer);
    let session: SessionSummary;
    try {
      session = (await invoke(await engine(), "createSession", [input, ...args.slice(1)])) as SessionSummary;
    } catch (error) {
      await grant?.revoke();
      throw error;
    }
    await grant?.bind(session.id);
    return session;
  }

  const lazyEngine = new Proxy({} as Engine, {
    get(_target, method) {
      const isServed = typeof method === "string" && (CALLABLE_METHODS.has(method) || method === "image");
      if (!isServed) return undefined;
      return async (...args: unknown[]) => {
        try {
          return await invoke(await engine(), method, args);
        } catch (error) {
          noteFailure(error);
          throw error;
        }
      };
    },
  });

  async function serveImage(imageId: string, url: URL): Promise<Response> {
    const bytes = await (await engine()).image(imageId as Parameters<Engine["image"]>[0]);
    const contentType = url.searchParams.get("mime") ?? "application/octet-stream";
    return new Response(bytes.slice(), { headers: { "content-type": contentType } });
  }

  async function relayEvents(ws: ServerWebSocket<EngineSocketData>): Promise<void> {
    const stream = ws.data.engineEvents;
    try {
      const iterator = (await engine()).events(stream.scope, stream.from)[Symbol.asyncIterator]();
      stream.stop = () => void iterator.return?.();
      if (stream.isClosed) stream.stop();
      while (!stream.isClosed) {
        const next = await iterator.next();
        if (next.done || stream.isClosed) break;
        ws.send(encodeJson(next.value));
      }
    } catch (error) {
      noteFailure(error);
      const engineError = error instanceof EngineError ? error : new EngineError("unavailable", String(error));
      if (!stream.isClosed) ws.send(JSON.stringify({ type: "error", error: { code: engineError.code, message: engineError.message } }));
    }
    if (!stream.isClosed) ws.close();
  }

  return {
    async handle(request, url) {
      if (url.pathname === "/engine/call") {
        if (request.method !== "POST") return Response.json({ error: "method_not_allowed" }, { status: 405 });
        return answering(() => call(request));
      }
      const image = IMAGE_PATH.exec(url.pathname);
      if (!image) return undefined;
      if (request.method !== "GET") return Response.json({ error: "method_not_allowed" }, { status: 405 });
      return answering(() => serveImage(decodeURIComponent(image[1]!), url));
    },

    upgrade(request, url, server) {
      const scope = eventScope(url);
      if (scope instanceof EngineError) return errorResponse(scope);
      const from = (url.searchParams.get("from") ?? undefined) as EventCursor;
      const data: EngineSocketData = { engineEvents: { scope, from, isClosed: false } };
      return server.upgrade(request, { data }) ? undefined : new Response("upgrade failed", { status: 400 });
    },

    websocket: {
      open: (ws) => void relayEvents(ws),
      close: (ws) => {
        const stream = ws.data.engineEvents;
        stream.isClosed = true;
        stream.stop?.();
      },
    },

    connection: lazyEngine,

    serveTools(server) {
      toolServer = server;
    },

    async close() {
      const open = connection;
      connection = undefined;
      // A connection that never opened has nothing to close.
      const opened = await open?.catch(() => undefined);
      await opened?.close();
    },
  };
}

function errorResponse(error: EngineError): Response {
  const body = {
    code: error.code,
    message: error.message,
    ...(error.capability ? { capability: error.capability } : {}),
    ...(error.field ? { field: error.field } : {}),
    ...(error.harness ? { harness: error.harness } : {}),
  };
  return Response.json({ error: body }, { status: STATUS_BY_CODE[error.code] });
}

async function readJson(request: Request): Promise<unknown> {
  try {
    return await request.json();
  } catch {
    throw new EngineError("invalid_input", "the body is not JSON");
  }
}

function parseCall(body: unknown): { method: string; args: unknown[] } {
  if (!isRecord(body) || typeof body.method !== "string" || !Array.isArray(body.args)) {
    throw new EngineError("invalid_input", "expected {method: string, args: array}");
  }
  if (!CALLABLE_METHODS.has(body.method)) throw new EngineError("invalid_input", `unknown engine method ${body.method}`);
  return { method: body.method, args: body.args };
}

/** Call `method` on `engine`; one the engine lacks fails `unsupported` with its capability. */
function invoke(engine: Engine, method: string, args: unknown[]): Promise<unknown> {
  const operation = (engine as unknown as Record<string, unknown>)[method];
  if (typeof operation !== "function") {
    const capability = LATER_METHOD_CAPABILITIES[method] as Capability;
    throw new EngineError("unsupported", `the engine does not support ${method}`, capability);
  }
  return operation.apply(engine, args);
}

/** The engine's arguments from their JSON forms: base64 image data becomes bytes. */
function decodeArguments(method: string, args: unknown[]): unknown[] {
  if (method === "send") return [args[0], withImageBytes(args[1]), ...args.slice(2)];
  return args;
}

/** `createSession`'s input with `role` turned into the agent definition, and the definition's tool grant. */
async function definedSession(
  input: unknown,
  rolesDirectory: string,
  toolServer: ToolServer | undefined,
): Promise<{ input: unknown; grant: RoleDefinition["grant"] }> {
  if (!isRecord(input)) throw new EngineError("invalid_input", "createSession expects an object");
  const { role, ...rest } = input;
  if (role === null) return { input: { ...rest, agent: EMPTY_DEFINITION }, grant: undefined };
  if (typeof rest.harness !== "string" || typeof rest.workspace !== "string") {
    throw new EngineError("invalid_input", "createSession expects harness and workspace strings");
  }
  const session = { harness: rest.harness as HarnessId, workspace: rest.workspace };
  const { agent, grant } = await roleDefinition(role, session, rolesDirectory, toolServer);
  return { input: { ...rest, agent }, grant };
}

function withImageBytes(input: unknown): unknown {
  if (!isRecord(input) || !Array.isArray(input.message)) return input;
  const message = input.message.map((content) =>
    isRecord(content) && content.type === "image" && typeof content.data === "string"
      ? { ...content, data: new Uint8Array(Buffer.from(content.data, "base64")) }
      : content,
  );
  return { ...input, message };
}

function eventScope(url: URL): EventScope | EngineError {
  const session = url.searchParams.get("session");
  const isAll = url.searchParams.get("all") === "1";
  if (session !== null && !isAll) return { session: session as Extract<EventScope, { session: unknown }>["session"] };
  if (isAll && session === null) return { all: true };
  return new EngineError("invalid_input", "expected ?session=<id> or ?all=1");
}

/** JSON with every `Set` as an array. */
function encodeJson(value: unknown): string {
  return JSON.stringify(value, (_key, field) => (field instanceof Set ? [...field] : field));
}
