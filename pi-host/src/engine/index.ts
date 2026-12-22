/**
 * Engine bridge: serves harness-bridge's `Engine` (the t3 engine) to the backend over HTTP and WS.
 *
 * - Consumes: harness-bridge (`connectT3`, contract engine-contract), `GIGACHAD_T3_URL` and the service token file
 *   `GIGACHAD_T3_TOKEN_FILE` (contract engine-host-api)
 * - Provides: `POST /engine/call`, `GET /engine/images/{imageId}`, `WS /engine/events` (contract engine-host-api);
 *   `POST /engine/resolve` (contract thread-config); `server.ts` mounts them behind the full token and the Origin check
 *
 * The only gigachad code that imports harness-bridge. Calls pass through unreshaped apart from the contract's JSON
 * forms: base64 image data in, `ReadonlySet` out as an array, `undefined` out as `null`. The engine connects on first
 * use and again after it failed `unavailable`. Every method passes through: a harness lacking a capability is refused
 * `unsupported` by the engine itself. An error body carries `capability`, `field` and `harness` when the `EngineError`
 * has them.
 *
 * Role threads (contract thread-config): `createSession` with a `role` name and optional `deviations` starts on the
 * resolved place (`roleDefinition.ts`: global place file, `roles/<role>.role.md`, the workspace repository's project
 * place file, the deviations): its harness, model, thinking and definition; a top-level harness, model or thinking is
 * refused `invalid_input`. `importNative` with a role resolves the same way in the session file's workspace, with the
 * import's harness as a deviation, and keeps the import's model. Both store the place's config version for the new
 * thread; `deleteSession` forgets it.
 * `role: null` keeps the explicit form: the caller's harness, model and thinking, the empty definition.
 * `POST /engine/resolve` `{workspace, role, deviations?}` answers a place read-only: what a new thread starts on and
 * why (provenance, layers, version), and whether it asks for its own worktree (`worktree`, contract places-worktree:
 * the backend opens the workspace, this bridge never does); a place or role file problem is `invalid_input`.
 *
 * Tool server (contract gigachad-tool-server, "Threads get their tools"): once `serveTools` named pi-host's tool server,
 * `createSession` with a place listing `serverTools` issues the thread's grant, binds it to the new session or revokes
 * it when `createSession` fails; `deleteSession` revokes the thread's token. `connection` is this bridge's lazy connection
 * as an `Engine` for the tool server and its tools: no second connection.
 *
 * Factory grants (contract thread-supervisor, section 3): a place listing `serverTools.factory` gets agent-factory's grant
 * through the `factory` CLI (`factoryGrants.ts`) the same way, for `createSession` and `importNative` alike: issued
 * before the engine call (a failed issue creates no session), bound to the new session, revoked by grant when the call
 * fails. A successful `deleteSession` revokes by session only a thread this process bound a factory grant to.
 *
 * Preview model pin (contract preview-model-pin): while `GIGACHAD_PREVIEW_MODEL` is set (`../gateway/previewModel.ts`),
 * every `createSession`, every imported thread, every `setModel` naming a model and every model the turn-start
 * refresh applies reach the engine with the pinned model, whatever the place or caller asks; harness and thinking
 * stay as they would be.
 *
 * Turn-start refresh: once `serveTools` also named the tool server's token state file and the backend's thread
 * records, every `send`, `runCommand` and `commands` (each may start the thread's agent process; `commands` lists them
 * from a short-lived one) first awaits `threadSetup.ts`'s refresh, also when the tool server calls them through
 * `connection`: the thread's place is resolved again and applied only when its config version changed. The refresh
 * never fails the call.
 *
 * Events socket (contract engine-events-resume): the cursor never travels in the URL, a `from` query is refused 400.
 * With `resume=1` the engine iteration starts only after the client's first frame `{type: "resume", from}`; an
 * invalid first frame gets an `invalid_input` error frame and a close. Without it the iteration starts at once from
 * now. Every other client frame is ignored. `server.ts` routes the engine sockets' frames to `websocket.message`.
 *
 * Thread deletion (contract session-browser): each `deleteSession` that succeeded is told to the one listener
 * `onSessionDeleted` set (`server.ts` hands it the browser sessions' `close`), after the tokens were revoked.
 */
import type { Server, ServerWebSocket, WebSocketHandler } from "bun";
import { readFile } from "node:fs/promises";
import { EngineError, type AgentDefinition, type Engine, type ErrorCode, type SessionId, type SessionSummary } from "harness-bridge";
import { connectT3 } from "harness-bridge/t3";
import type { ToolGrant, ToolServer } from "harness-bridge/tools";
import { stateDir } from "../auth.ts";
import { isRecord } from "../json.ts";
import { PREVIEW_MODEL } from "../gateway/previewModel.ts";
import { createFactoryGrants, type FactoryGrants } from "./factoryGrants.ts";
import { forkDefinitionStore, type ForkDefinitionStore } from "./forkDefinition.ts";
import { grantedAgent, parseDeviations, placeSetup, resolveThreadPlace, ROLES_DIRECTORY, type PlaceOptions } from "./roleDefinition.ts";
import { configVersionStore, createThreadSetup, type ConfigVersions, type ThreadRecords, type ThreadSetup } from "./threadSetup.ts";

const ENGINE_URL = process.env.GIGACHAD_T3_URL ?? "http://127.0.0.1:8310";
const ENGINE_TOKEN_PATH = process.env.GIGACHAD_T3_TOKEN_FILE ?? `${stateDir}/t3-engine.token`;
/**
 * Where the engine stores threads' agent definitions. Must follow run-t3-engine.sh's base dir
 * (`${XDG_STATE_HOME:-~/.local/state}/gigachad-bot/t3`): one engine serves development and production alike.
 */
const ENGINE_DEFINITIONS_DIRECTORY = `${stateDir}/t3/userdata/gigachad/agent-definitions`;

/** Engine methods that may start a thread's agent process, which loads the thread's stored definition. */
const PROCESS_STARTING_METHODS: ReadonlySet<string> = new Set(["send", "runCommand", "commands"]);

/**
 * Engine methods served by `POST /engine/call`: all but `events`, `image` and `close`, which have their own routes.
 * Typed as `Engine` keys so the types gate fails when the pinned harness-bridge lacks one.
 */
const CALLABLE_METHOD_NAMES: readonly (keyof Engine)[] = [
  "harnesses", "usage", "createSession", "getSession", "list", "search", "archive", "pin", "importNative", "send",
  "interrupt", "awaitTurn", "transcript", "contextUsage", "checkpoints", "rewind", "fork", "diff", "browser",
  "answerSecret", "setModel", "commands", "runCommand", "pendingDialogs", "answerDialog", "deleteSession",
  "pendingMessages", "removeTurn", "contextBreakdown", "resyncNative",
];
const CALLABLE_METHODS: ReadonlySet<string> = new Set(CALLABLE_METHOD_NAMES);

/** The definition `role: null` stands for. */
const EMPTY_DEFINITION: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

/** `createSession`'s fields a role thread takes from its place, never from the caller. */
const MODEL_FIELDS = ["harness", "model", "thinking"] as const;

const RESOLVE_PATH = "/engine/resolve";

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

/**
 * The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
 * engine iteration.
 */
export type EngineSocketData = {
  engineEvents: { scope: EventScope; isAwaitingResume: boolean; stop?: () => void; isClosed: boolean };
};

type SocketUpgrader = Pick<Server<EngineSocketData>, "upgrade">;

export type EngineBridge = {
  /** Answer `/engine/call` and `/engine/images/*`, undefined for any other path. */
  handle(request: Request, url: URL): Promise<Response | undefined>;
  /** Upgrade an `/engine/events` request; undefined once upgraded. */
  upgrade(request: Request, url: URL, server: SocketUpgrader): Response | undefined;
  websocket: Pick<WebSocketHandler<EngineSocketData>, "open" | "message" | "close">;
  /**
   * The bridge's connection as an `Engine`: each call connects on first use and reconnects after `unavailable`.
   * Only the methods of `POST /engine/call` and `image`; `events`, `capabilities` and `close` are absent.
   */
  connection: Engine;
  /**
   * Issue, bind and revoke threads' tool grants on `server` from now on; with `setup`, refresh role threads' place
   * from their backend `records` before a call that may start their agent process (`definitions` defaults to the
   * engine's own store).
   */
  serveTools(server: ToolServer, setup?: { tokenStatePath: string; records: ThreadRecords; definitions?: ForkDefinitionStore }): void;
  /** Learn each session `deleteSession` deleted, from now on; a later listener replaces the earlier one. */
  onSessionDeleted(listener: (session: SessionId) => void): void;
  close(): Promise<void>;
};

/** Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used. */
export async function connectEngine(): Promise<Engine> {
  return connectT3({ url: ENGINE_URL, token: await readEngineToken() });
}

async function readEngineToken(): Promise<string> {
  try {
    return (await readFile(ENGINE_TOKEN_PATH, "utf8")).trim();
  } catch (error) {
    throw new EngineError("unavailable", `engine token file ${ENGINE_TOKEN_PATH} is unreadable: ${String(error)}`);
  }
}

/**
 * A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read
 * from `rolesDirectory`; `globalPlaceFile` is the global place file (undefined: harness-bridge's default, null: none);
 * `pinnedModel` replaces the model of every thread start and model change; `factoryGrants` holds agent-factory's
 * grants; `configVersions` each thread's last applied config version (default: in memory).
 */
export interface EngineBridgeOptions {
  connect?: () => Promise<Engine>;
  rolesDirectory?: string;
  globalPlaceFile?: string | null;
  pinnedModel?: string;
  factoryGrants?: FactoryGrants;
  configVersions?: ConfigVersions;
}

export function createEngineBridge({
  connect = connectEngine,
  rolesDirectory = ROLES_DIRECTORY,
  globalPlaceFile,
  pinnedModel = PREVIEW_MODEL,
  factoryGrants = createFactoryGrants(),
  configVersions = configVersionStore(),
}: EngineBridgeOptions = {}): EngineBridge {
  const placeOptions: PlaceOptions = { rolesDirectory, globalPlaceFile };
  let connection: Promise<Engine> | undefined;
  let toolServer: ToolServer | undefined;
  let threadSetup: ThreadSetup | undefined;
  let sessionDeleted: ((session: SessionId) => void) | undefined;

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
    const result =
      method === "createSession"
        ? await createSession(args)
        : method === "importNative"
          ? await importNative(args)
          : await callEngine(method, args);
    return new Response(encodeJson({ result: result ?? null }), { headers: { "content-type": "application/json" } });
  }

  /** `input` with its model replaced by the pinned one, unchanged without a pin. */
  function withPinnedModel(input: Record<string, unknown>): Record<string, unknown> {
    return pinnedModel === undefined ? input : { ...input, model: pinnedModel };
  }

  /** A `setModel` naming a model names the pinned one instead; a thinking-only change passes as it is. */
  function pinnedArguments(method: string, args: unknown[]): unknown[] {
    const change = args[1];
    const isModelChange = method === "setModel" && isRecord(change) && change.model !== undefined;
    return isModelChange ? [args[0], withPinnedModel(change), ...args.slice(2)] : args;
  }

  /** Refresh the setup of the thread a process-starting call names; any other call passes at once. */
  async function refreshedBeforeStart(connected: Engine, method: string, args: unknown[]): Promise<void> {
    const session = args[0];
    if (!threadSetup || !PROCESS_STARTING_METHODS.has(method) || typeof session !== "string") return;
    await threadSetup.refresh(connected, session as SessionId);
  }

  async function callEngine(method: string, args: unknown[]): Promise<unknown> {
    const connected = await engine();
    await refreshedBeforeStart(connected, method, args);
    const result = await invoke(connected, method, decodeArguments(method, pinnedArguments(method, args)));
    if (method === "deleteSession") {
      await toolServer?.revoke(args[0] as SessionId);
      await factoryGrants.revokeSession(args[0] as SessionId);
      await configVersions.delete(args[0] as SessionId).catch((error: unknown) => {
        console.error(`pi-host: forgetting the config version of deleted thread ${String(args[0])} failed: ${String(error)}`);
      });
      sessionDeleted?.(args[0] as SessionId);
    }
    return result;
  }

  /**
   * `createSession` on its role's resolved place: harness, model, thinking and definition; its tool grants are bound
   * to the new session, revoked on failure, and the place's version is stored for it. `role: null` keeps the explicit form.
   */
  async function createSession(args: unknown[]): Promise<unknown> {
    const input = args[0];
    if (!isRecord(input)) throw new EngineError("invalid_input", "createSession expects an object");
    const { role, deviations, ...request } = input;
    const start = (sessionInput: Record<string, unknown>) => async () =>
      invoke(await engine(), "createSession", [withPinnedModel(sessionInput), ...args.slice(1)]);
    if (role === null) return start(emptyDefinitionInput(request))();

    const chosenField = MODEL_FIELDS.find((field) => request[field] !== undefined);
    if (chosenField !== undefined) {
      throw new EngineError("invalid_input", `createSession with a role takes ${chosenField} from its deviations, not top level`);
    }
    if (typeof request.workspace !== "string") throw new EngineError("invalid_input", "createSession expects a workspace string");
    const place = await resolveThreadPlace(request.workspace, role, parseDeviations(deviations), placeOptions);
    const { agent, grants } = await grantedAgent(await placeSetup(place, toolServer), role as string, toolServer, factoryGrants);
    const { harness, model, thinking } = place;
    const sessionInput = { ...request, harness, model, ...(thinking === undefined ? {} : { thinking }), agent };
    const session = await grantedSession(grants, start(sessionInput));
    await storedVersion(session.id, place.version);
    return session;
  }

  /** Store a new thread's config version; a failure only costs one rebuild at the thread's next turn. */
  async function storedVersion(session: SessionId, version: string): Promise<void> {
    try {
      await configVersions.set(session, version);
    } catch (error) {
      console.error(`pi-host: storing the config version of thread ${session} failed: ${String(error)}`);
    }
  }

  /** The session `start` creates, with `grants` bound to it; when `start` or a bind fails they are revoked. */
  async function grantedSession(grants: readonly ToolGrant[], start: () => Promise<unknown>): Promise<SessionSummary> {
    let session: SessionSummary;
    try {
      session = (await start()) as SessionSummary;
    } catch (error) {
      await Promise.all(grants.map((grant) => grant.revoke()));
      throw error;
    }
    try {
      await Promise.all(grants.map((grant) => grant.bind(session.id)));
    } catch (error) {
      await Promise.allSettled(grants.map((grant) => grant.revoke()));
      throw error;
    }
    return session;
  }

  /**
   * `importNative` with an optional `role`: the definition of its place resolved in the session file's workspace, as
   * `createSession` does, with the import's harness as a deviation (the backend records it so, and the first refresh
   * resolves alike). The model stays the import's own.
   */
  async function importNative(args: unknown[]): Promise<unknown> {
    const input = args[0];
    if (!isRecord(input)) throw new EngineError("invalid_input", "importNative expects an object");
    const { role, deviations, ...request } = input;
    if (typeof request.path !== "string") throw new EngineError("invalid_input", "importNative expects a path string");
    if (role === undefined || role === null) {
      return withSessionModel((await callEngine("importNative", [request])) as SessionSummary, request.path);
    }
    if (typeof request.harness !== "string") {
      throw new EngineError("invalid_input", "importNative with a role expects a harness string");
    }
    const workspace = await sessionWorkspace(request.path);
    const importDeviations = { ...parseDeviations(deviations), harness: request.harness };
    const place = await resolveThreadPlace(workspace, role, importDeviations, placeOptions);
    const { agent, grants } = await grantedAgent(await placeSetup(place, toolServer), role as string, toolServer, factoryGrants);
    const session = await grantedSession(grants, async () => invoke(await engine(), "importNative", [{ ...request, agent }]));
    await storedVersion(session.id, place.version);
    return withSessionModel(session, request.path);
  }

  /** `POST /engine/resolve`: the place of a thread with `role` and `deviations` in `workspace`, read-only. */
  async function resolveRoute(request: Request): Promise<Response> {
    const body = await readJson(request);
    if (!isRecord(body) || typeof body.workspace !== "string") {
      throw new EngineError("invalid_input", "expected {workspace: string, role: string, deviations?: object}");
    }
    const place = await resolveThreadPlace(body.workspace, body.role, parseDeviations(body.deviations), placeOptions);
    const { harness, model, thinking, worktree, serverTools, provenance, layers, version } = place;
    return Response.json({ harness, model, thinking: thinking ?? null, worktree, serverTools, provenance, layers, version });
  }

  /**
   * An imported session left on Pi's inherited "default" model shows no model name. Set the
   * model and thinking level the session file last used, so the thread names the real model. A pin
   * sets the pinned model instead, on any imported session not already on it.
   */
  async function withSessionModel(session: SessionSummary, path: string): Promise<SessionSummary> {
    if (pinnedModel !== undefined) {
      if (session.model === pinnedModel) return session;
      return (await invoke(await engine(), "setModel", [session.id, { model: pinnedModel }])) as SessionSummary;
    }
    if (session.model !== PI_INHERITED_MODEL) return session;
    const last = await lastSessionModel(path);
    if (last.model === undefined) return session;
    for (const input of [last, { model: last.model }]) {
      try {
        return (await invoke(await engine(), "setModel", [session.id, input])) as SessionSummary;
      } catch (error) {
        console.warn(`imported ${session.id}: setModel ${JSON.stringify(input)} failed`, error);
      }
    }
    return session;
  }

  const lazyEngine = new Proxy({} as Engine, {
    get(_target, method) {
      const isServed = typeof method === "string" && (CALLABLE_METHODS.has(method) || method === "image");
      if (!isServed) return undefined;
      return async (...args: unknown[]) => {
        try {
          const connected = await engine();
          await refreshedBeforeStart(connected, method, args);
          return await invoke(connected, method, args);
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

  async function relayEvents(ws: ServerWebSocket<EngineSocketData>, from: EventCursor | undefined): Promise<void> {
    const stream = ws.data.engineEvents;
    try {
      const iterator = (await engine()).events(stream.scope, from)[Symbol.asyncIterator]();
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
      if (!stream.isClosed) sendError(ws, engineError);
    }
    if (!stream.isClosed) ws.close();
  }

  /** Start relaying from the cursor of the socket's first frame; any later frame is ignored. */
  function resumeEvents(ws: ServerWebSocket<EngineSocketData>, message: string | Buffer): void {
    const stream = ws.data.engineEvents;
    if (!stream.isAwaitingResume) return;
    stream.isAwaitingResume = false;
    const from = resumeCursor(message);
    if (from instanceof EngineError) {
      sendError(ws, from);
      ws.close();
      return;
    }
    void relayEvents(ws, from);
  }

  return {
    async handle(request, url) {
      if (url.pathname === "/engine/call") {
        if (request.method !== "POST") return Response.json({ error: "method_not_allowed" }, { status: 405 });
        return answering(() => call(request));
      }
      if (url.pathname === RESOLVE_PATH) {
        if (request.method !== "POST") return Response.json({ error: "method_not_allowed" }, { status: 405 });
        return answering(() => resolveRoute(request));
      }
      const image = IMAGE_PATH.exec(url.pathname);
      if (!image) return undefined;
      if (request.method !== "GET") return Response.json({ error: "method_not_allowed" }, { status: 405 });
      return answering(() => serveImage(decodeURIComponent(image[1]!), url));
    },

    upgrade(request, url, server) {
      const scope = eventScope(url);
      if (scope instanceof EngineError) return errorResponse(scope);
      if (url.searchParams.has("from")) {
        return errorResponse(new EngineError("invalid_input", "the cursor goes in the resume frame, not in the URL"));
      }
      const isAwaitingResume = url.searchParams.get("resume") === "1";
      const data: EngineSocketData = { engineEvents: { scope, isAwaitingResume, isClosed: false } };
      return server.upgrade(request, { data }) ? undefined : new Response("upgrade failed", { status: 400 });
    },

    websocket: {
      open: (ws) => {
        if (!ws.data.engineEvents.isAwaitingResume) void relayEvents(ws, undefined);
      },
      message: resumeEvents,
      close: (ws) => {
        const stream = ws.data.engineEvents;
        stream.isClosed = true;
        stream.stop?.();
      },
    },

    connection: lazyEngine,

    serveTools(server, setup) {
      toolServer = server;
      if (!setup) return;
      const definitions =
        setup.definitions ?? forkDefinitionStore({ url: ENGINE_URL, readToken: readEngineToken, directory: ENGINE_DEFINITIONS_DIRECTORY });
      threadSetup = createThreadSetup({
        toolServer: server,
        tokenStatePath: setup.tokenStatePath,
        records: setup.records,
        versions: configVersions,
        definitions,
        places: placeOptions,
        factoryGrants,
        pinnedModel,
      });
    },

    onSessionDeleted(listener) {
      sessionDeleted = listener;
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

function sendError(ws: ServerWebSocket<EngineSocketData>, error: EngineError): void {
  ws.send(JSON.stringify({ type: "error", error: { code: error.code, message: error.message } }));
}

/** The cursor of a resume frame `{"type": "resume", "from": "<cursor>"}`; never echoes the frame, which holds it. */
function resumeCursor(message: string | Buffer): EventCursor | EngineError {
  if (typeof message !== "string") return new EngineError("invalid_input", "the resume frame must be a text frame");
  let frame: unknown;
  try {
    frame = JSON.parse(message);
  } catch {
    return new EngineError("invalid_input", "the resume frame is not JSON");
  }
  const from = isRecord(frame) && frame.type === "resume" ? frame.from : undefined;
  if (typeof from !== "string" || from === "") return new EngineError("invalid_input", 'expected {"type": "resume", "from": "<cursor>"}');
  return from as EventCursor;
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

/** Call `method` on `engine` with `args`; an engine without it is a broken install and fails loudly, never `unsupported`. */
function invoke(engine: Engine, method: string, args: unknown[]): Promise<unknown> {
  const operation = (engine as unknown as Record<string, unknown>)[method];
  if (typeof operation !== "function") throw new Error(`the engine has no method ${method}: harness-bridge is not the pinned version`);
  return operation.apply(engine, args);
}

/** The engine's arguments from their JSON forms: base64 image data becomes bytes. */
function decodeArguments(method: string, args: unknown[]): unknown[] {
  if (method === "send") return [args[0], withImageBytes(args[1]), ...args.slice(2)];
  return args;
}

/** `createSession`'s input for `role: null`: the caller's harness, model and thinking with the empty definition. */
function emptyDefinitionInput(request: Record<string, unknown>): Record<string, unknown> {
  if (typeof request.harness !== "string") {
    throw new EngineError("invalid_input", "createSession with role null needs a harness: no role defaults to take it from");
  }
  return { ...request, agent: EMPTY_DEFINITION };
}

/** The model id the fork's pi-bare harness uses for "whatever Pi would pick". */
const PI_INHERITED_MODEL = "default";

/** The last `provider/model` and thinking level a Pi session file switched to. */
export async function lastSessionModel(path: string): Promise<{ model?: string; thinking?: string }> {
  const last: { model?: string; thinking?: string } = {};
  for (const line of (await Bun.file(path).text()).split("\n")) {
    if (!line.includes("_change")) continue;
    let entry: unknown;
    try {
      entry = JSON.parse(line);
    } catch {
      continue;
    }
    if (!isRecord(entry)) continue;
    if (entry.type === "model_change" && typeof entry.provider === "string" && typeof entry.modelId === "string") {
      last.model = `${entry.provider}/${entry.modelId}`;
    } else if (entry.type === "thinking_level_change" && typeof entry.thinkingLevel === "string") {
      last.thinking = entry.thinkingLevel;
    }
  }
  return last;
}

/** The `cwd` of the Pi session file at `path`, read from its header line. */
async function sessionWorkspace(path: string): Promise<string> {
  const firstLine = (await Bun.file(path).text()).split("\n", 1)[0] ?? "";
  let header: unknown;
  try {
    header = JSON.parse(firstLine);
  } catch {
    throw new EngineError("invalid_input", `${path} has no session header`);
  }
  if (!isRecord(header) || typeof header.cwd !== "string") throw new EngineError("invalid_input", `${path} names no cwd`);
  return header.cwd;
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
