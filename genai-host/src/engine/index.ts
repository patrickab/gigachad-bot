/**
 * Serves the agent engine to the backend over HTTP and a websocket, and to genai-host's own tools as a connection. It
 * turns a role, an agent and deviations into a new thread's setup and brings a thread's setup up to date before a turn.
 */
import type { Server, ServerWebSocket, WebSocketHandler } from "bun";
import { isAbsolute, join } from "node:path";
import { EngineError, listSkills, readSkill, type AgentDefinition, type AgentRef, type AgentSource, type Engine, type ErrorCode, type LayerKind, type ResolvedPlace, type SessionId, type SessionSummary, type ThinkingLevel } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import type { RunningToolServer } from "harness-bridge/tools";
import { measure } from "perf";
import addresses from "../../../deploy/addresses.json";
import { gatewayTokenPath, loadToken, methodNotAllowed } from "../auth.ts";
import { isRecord } from "../json.ts";
import { PREVIEW_PIN, type PreviewPin } from "../gateway/previewModel.ts";
import { createThreadAgents, requestedAgent } from "./agents.ts";
import { createFactoryGrants, type FactoryGrants, type ThreadGrant } from "./factoryGrants.ts";
import { createOwnThreadsGuard } from "./ownThreads.ts";
import { PiThreadsEngine } from "./piThreads.ts";
import { grantedAgent, parseDeviations, placeSetup, resolveThreadPlace, ROLES_DIRECTORY, type PlaceOptions } from "./roleDefinition.ts";
import { configVersionStore, createThreadSetup, runnableThinking, type ConfigVersions, type ThreadRecords, type ThreadSetup } from "./threadSetup.ts";
import { openThreadsStore } from "./threadsStore.ts";

/** Engine methods that may start a thread's agent process, which loads the thread's current definition. */
const PROCESS_STARTING_METHODS: ReadonlySet<string> = new Set(["send", "sendOnce", "injectContext", "runCommand", "commands", "btw", "handoff"]);

/** Engine methods served by `POST /engine/call`. */
const CALLABLE_METHOD_NAMES = [
  "harnesses", "createSession", "getSession", "list", "search", "archive", "pin", "setVisibility", "rename", "send", "interrupt",
  "awaitTurn", "sessionUsage", "transcript", "contextUsage", "checkpoints", "rewind", "fork", "setModel", "commands", "runCommand",
  "pendingDialogs", "answerDialog", "deleteSession", "requireDeletable", "pendingMessages", "takeBackPending", "steerPending", "removeTurn", "contextBreakdown", "moveSession",
  "injectContext", "btw", "handoff", "sendOnce", "sentTurn",
] as const satisfies readonly (keyof Engine)[];
const CALLABLE_METHODS: ReadonlySet<string> = new Set(CALLABLE_METHOD_NAMES);

/** Engine methods `connection` serves and `POST /engine/call` refuses. */
const CONNECTION_ONLY_METHOD_NAMES = ["image", "setAgent"] as const satisfies readonly (keyof Engine)[];
const CONNECTION_METHOD_NAMES = [...CALLABLE_METHOD_NAMES, ...CONNECTION_ONLY_METHOD_NAMES];

/** Waits for a turn to end by design, so its duration says nothing about a stall. */
const TURN_WAITING_METHOD: keyof Engine = "awaitTurn";

/** Wait for a model, which the Pi service records as `model.call`: an `engine.call` record would hold model time. */
const MODEL_WAITING_METHODS: ReadonlySet<string> = new Set(["btw", "handoff"]);

/** A request or engine call answered slower than this is logged, so a stall names its route or method. */
const SLOW_REQUEST_MS = 5_000;

const EMPTY_DEFINITION: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

/** `createSession`'s fields a role thread takes from its place, never from the caller. */
const MODEL_FIELDS = ["harness", "model", "thinking"] as const;

export const CALL_PATH = "/engine/call";
const RESOLVE_PATH = "/engine/resolve";

const STATUS_BY_CODE: Record<ErrorCode, number> = {
  invalid_input: 400,
  not_found: 404,
  conflict: 409,
  unsupported: 409,
  cursor_expired: 410,
  client_outdated: 503,
  unavailable: 503,
  outdated: 503,
  // genai-host's own engine token is wrong: a server fault, not the caller's.
  unauthorized: 502,
};

const AGENTS_PATH = "/engine/agents";
const SKILLS_PATH = "/engine/skills";
const IMAGE_PATH = /^\/engine\/images\/([^/]+)$/;
export const EVENTS_PATH = "/engine/events";

type EventScope = Parameters<Engine["events"]>[0];
type EventCursor = Parameters<Engine["events"]>[1];

export type EngineSocketData = {
  engineEvents: {
    scope: EventScope;
    /** Until the client's first frame named the cursor to go on from. */
    isAwaitingResume: boolean;
    stop?: () => void;
    /** Goes on with a relay that waits for a slow reader. */
    drained?: () => void;
    isClosed: boolean;
  };
};

type SocketUpgrader = Pick<Server<EngineSocketData>, "upgrade">;

/** The engine as genai-host's own code reaches it: each call connects when needed, and a deletion also cleans up after the thread. */
export type EngineConnection = Pick<Engine, (typeof CONNECTION_METHOD_NAMES)[number]>;

/** The tool server threads get their tools from, and what its host wants to hear of. */
export type ServedTools = {
  server: RunningToolServer;
  /** Called once turns can start. */
  started?(): void;
  /** Called after each deletion. */
  sessionDeleted?(session: SessionId): void;
  /** Called after a session was archived, not when it comes back. */
  sessionArchived?(session: SessionId): void;
};

export type EngineBridge = {
  /** Undefined for a path that is not the bridge's. */
  handle(request: Request, url: URL): Promise<Response | undefined>;
  /** Upgrades an `/engine/events` request; undefined once upgraded. */
  upgrade(request: Request, url: URL, server: SocketUpgrader): Response | undefined;
  websocket: Pick<WebSocketHandler<EngineSocketData>, "open" | "message" | "drain" | "close">;
  /** A call that can start a turn waits here until `serveTools` was called. */
  connection: EngineConnection;
  /** From now on threads get their grants on `tools`, and their setup is refreshed from `records` before a turn. */
  serveTools(tools: ServedTools, setup: { records: ThreadRecords }): void;
  close(): Promise<void>;
};

type PlaceRequest = { workspace: string; role: unknown; deviations: unknown; agent: unknown };

/** What `ServerWebSocket.send` answers besides the bytes sent. */
const SEND_WAITS = -1;
const SEND_DROPPED = 0;

/** How long a call waits for the keeper to bring the engine service back; below the backend's 10 s request timeout. */
const ENGINE_SERVICE_WAIT_MS = 8_000;

async function connectPiThreads(): Promise<Engine> {
  // Never starts the service itself: its turns would end with genai-host's next restart
  const pi = await connectPi({ runningServiceOnly: { waitMs: ENGINE_SERVICE_WAIT_MS } });
  return new PiThreadsEngine({ pi, store: openThreadsStore() });
}

/** Where this genai-host listens. */
export function listenAddress(): { hostname: string; port: number } {
  const { host, port } = addresses.development.genaiHost;
  return {
    hostname: process.env.GENAI_HOST_BIND_HOST ?? host,
    port: Number(process.env.GENAI_HOST_PORT || port),
  };
}

/** The engine whose service and sessions lie in `directory`, started when it does not run. */
async function connectOwnEngine(directory: string, perfInstance?: string): Promise<Engine> {
  if (!isAbsolute(directory)) throw new Error(`GIGACHAD_ENGINE_DIR must be an absolute folder, got ${directory}`);
  const { hostname, port } = listenAddress();
  const environment = {
    PI_GATEWAY_URL: `http://${hostname}:${port}/v1`,
    PI_GATEWAY_TOKEN: await loadToken(gatewayTokenPath),
    ...(perfInstance === undefined ? {} : { GIGACHAD_PERF_INSTANCE: perfInstance }),
  };
  return connectPi({
    sessionsDir: join(directory, "sessions"),
    stateDir: join(directory, "state"),
    ownService: { environment },
  });
}

export interface EngineBridgeOptions {
  /** Opens the engine; called on first use, and again after it failed. */
  connect?: () => Promise<Engine>;
  /** Folder of the `<name>.role.md` files. */
  rolesDirectory?: string;
  /** undefined -> `~/.config/agents/place.md`, null -> none */
  globalPlaceFile?: string | null;
  /** Decides the model of every thread start, turn and model change; null -> none, undefined -> this genai-host's */
  previewPin?: PreviewPin | null;
  /** Issues, binds and revokes threads' access to the agent factory's tools. */
  factoryGrants?: FactoryGrants;
  /** The setup version last applied to each thread; left out: kept in memory. */
  configVersions?: ConfigVersions;
  /** File listing the only threads that may be changed; unset or empty: every thread may. */
  ownThreadsFile?: string;
  /** Absolute folder of an engine of this genai-host's own; unset or empty: the machine's shared engine. */
  engineDirectory?: string;
  /** Folder of the user's skills. */
  skillLibrary?: string;
  /** Folder of the user's agents. */
  agentsDirectory?: string;
  /** Folder of the prompts agents name. */
  promptsDirectory?: string;
  /** The installed agents; left out: the machine's library. */
  installed?: AgentSource;
  /** Gives agents the connectors they name. */
  connectorLayer?: LayerKind;
  /** Turns on performance recording in an engine of its own, under this instance name. */
  perfInstance?: string;
}

export function createEngineBridge({
  engineDirectory = process.env.GIGACHAD_ENGINE_DIR,
  perfInstance,
  connect = engineDirectory ? () => connectOwnEngine(engineDirectory, perfInstance) : connectPiThreads,
  rolesDirectory = ROLES_DIRECTORY,
  globalPlaceFile,
  previewPin: givenPin = PREVIEW_PIN,
  factoryGrants = createFactoryGrants(),
  configVersions = configVersionStore(),
  ownThreadsFile = process.env.GIGACHAD_OWN_THREADS_FILE,
  skillLibrary,
  agentsDirectory,
  promptsDirectory,
  installed,
  connectorLayer,
}: EngineBridgeOptions = {}): EngineBridge {
  const previewPin = givenPin ?? undefined;
  const ownThreadsGuard = ownThreadsFile ? createOwnThreadsGuard(ownThreadsFile) : undefined;
  const newThreadPlaces: PlaceOptions = { rolesDirectory, globalPlaceFile, hasPlugins: hasReachablePlugins };
  let connection: Promise<Engine> | undefined;
  let served: { tools: ServedTools; records: ThreadRecords; threadSetup: ThreadSetup } | undefined;
  const toolsServed = Promise.withResolvers<void>();
  const agents = createThreadAgents({
    agentsDirectory,
    promptsDirectory,
    skillLibrary,
    installed,
    connectorLayer,
    engine,
    serverTools: () => (served ? { [served.tools.server.name]: served.tools.server.toolNames } : {}),
  });

  /** A lookup that fails counts as no plugins: a silent backend must keep no new thread from starting. */
  async function hasReachablePlugins(workspace: string): Promise<boolean> {
    if (served === undefined) return false;
    try {
      return await served.records.hasPlugins(workspace);
    } catch (error) {
      console.error(`genai-host: looking up the plugins of ${workspace} failed, taken as none: ${String(error)}`);
      return false;
    }
  }

  function engine(): Promise<Engine> {
    if (connection) return connection;
    const opening = connect();
    connection = opening;
    opening.catch(() => {
      if (connection === opening) connection = undefined;
    });
    return opening;
  }

  async function answering(produce: () => Promise<Response>): Promise<Response> {
    try {
      return await produce();
    } catch (error) {
      if (!(error instanceof EngineError)) throw error;
      return errorResponse(error);
    }
  }

  async function call(request: Request): Promise<Response> {
    const { method, args } = parseCall(await readJson(request));
    const result = await loggedWhenSlow(method, () => (method === "createSession" ? createSession(args) : callAsRequested(method, args)));
    return new Response(encodeJson({ result: result ?? null }), { headers: { "content-type": "application/json" } });
  }

  /** `input` with the model the pin allows for `requested` and a thinking level that model has. */
  async function withPinnedModel(input: Record<string, unknown>, requested = input.model): Promise<Record<string, unknown>> {
    if (previewPin === undefined) return input;
    const model = await previewPin.runs(requested);
    const { thinking: requestedThinking, ...unchanged } = input;
    const thinking = await runnableThinking(await engine(), model, requestedThinking as ThinkingLevel | undefined);
    return { ...unchanged, model, ...(thinking === undefined ? {} : { thinking }) };
  }

  async function pinnedArguments(method: string, args: unknown[]): Promise<unknown[]> {
    const change = args[1];
    const isModelOrThinkingChange =
      method === "setModel" && isRecord(change) && (change.model !== undefined || change.thinking !== undefined);
    if (previewPin === undefined || !isModelOrThinkingChange) return args;
    // A change of the level alone stays on the thread's model
    const requested = change.model ?? (await (await engine()).getSession(args[0] as SessionId)).model;
    return [args[0], await withPinnedModel(change, requested), ...args.slice(2)];
  }

  async function refreshedBeforeStart(connected: Engine, method: string, args: unknown[]): Promise<void> {
    const session = args[0];
    if (served === undefined || !PROCESS_STARTING_METHODS.has(method) || typeof session !== "string") return;
    if (connected instanceof PiThreadsEngine && (await connected.isFrozen(session as SessionId))) return;
    await served.threadSetup.refresh(connected, session as SessionId);
  }

  /** Moves the idle thread a call is about to run a model on to the pinned one: it may be older than the pin. */
  async function pinnedBeforeStart(connected: Engine, method: string, args: unknown[]): Promise<void> {
    const session = args[0];
    if (previewPin === undefined || method === "commands" || !PROCESS_STARTING_METHODS.has(method) || typeof session !== "string") return;
    const { model, status, thinking } = await connected.getSession(session as SessionId);
    // A running thread keeps its model: only a turn started before the pin can be on another one
    if (status === "running" || model === (await previewPin.runs(model))) return;
    const change = await withPinnedModel(thinking === null ? {} : { thinking }, model);
    await connected.setModel(session as SessionId, change as Parameters<Engine["setModel"]>[1]);
  }

  /** The one way to the engine: refuses changes to foreign threads, refreshes the setup before a turn, cleans up after a deletion. */
  async function callEngine(method: string, args: unknown[]): Promise<unknown> {
    const run = async () => {
      const connected = await engine();
      await refreshedBeforeStart(connected, method, args);
      await pinnedBeforeStart(connected, method, args);
      return invoke(connected, method, args);
    };
    const result = await (ownThreadsGuard ? ownThreadsGuard({ method, args, engine, run }) : run());
    if (method === "deleteSession") await cleanUpAfterDeletion(args[0] as SessionId);
    if (method === "archive" && args[1] === true) served?.tools.sessionArchived?.(args[0] as SessionId);
    return result;
  }

  async function cleanUpAfterDeletion(session: SessionId): Promise<void> {
    await served?.tools.server.revoke(session);
    await factoryGrants.revokeSession(session);
    await configVersions.delete(session).catch((error: unknown) => {
      console.error(`genai-host: forgetting the config version of deleted thread ${session} failed: ${String(error)}`);
    });
    served?.tools.sessionDeleted?.(session);
  }

  /** Calls the engine with the arguments of a request: images decoded, a model change pinned. */
  async function callAsRequested(method: string, args: unknown[]): Promise<unknown> {
    return callEngine(method, decodeArguments(method, await pinnedArguments(method, args)));
  }

  /** Starts a thread on its role's place, with its tool grants; with `role: null` on the caller's harness, model and thinking alone. */
  async function createSession(args: unknown[]): Promise<unknown> {
    const input = args[0];
    if (!isRecord(input)) throw new EngineError("invalid_input", "createSession expects an object");
    const { role, deviations, agent: agentInput, ...request } = input;
    const start = (sessionInput: Record<string, unknown>) => async () =>
      callEngine("createSession", [await withPinnedModel(sessionInput), ...args.slice(1)]);
    if (role === null) {
      if (agentInput !== undefined && agentInput !== null) throw new EngineError("invalid_input", "createSession with role null takes no agent");
      return start(emptyDefinitionInput(request))();
    }

    const chosenField = MODEL_FIELDS.find((field) => request[field] !== undefined);
    if (chosenField !== undefined) {
      throw new EngineError("invalid_input", `createSession with a role takes ${chosenField} from its deviations, not top level`);
    }
    if (typeof request.workspace !== "string") throw new EngineError("invalid_input", "createSession expects a workspace string");
    const { place } = await requestedPlace({ workspace: request.workspace, role, deviations, agent: agentInput });
    const toolServer = served?.tools.server;
    const { agent, grants } = await grantedAgent(await placeSetup(place, toolServer), role as string, toolServer, factoryGrants);
    const { harness, model, thinking } = place;
    const sessionInput = { ...request, harness, model, ...(thinking === undefined ? {} : { thinking }), agent };
    const session = await grantedSession(grants, start(sessionInput));
    await storedVersion(session.id, place.version);
    return session;
  }

  async function requestedPlace(request: PlaceRequest): Promise<{ place: ResolvedPlace; agentRef: AgentRef | undefined }> {
    const agentRef = await requestedAgent(request.agent, agents);
    const agent = agentRef && { ref: agentRef, registry: agents };
    const place = await resolveThreadPlace(request.workspace, request.role, parseDeviations(request.deviations), newThreadPlaces, agent);
    return { place, agentRef };
  }

  /** A failure is only logged: it costs one rebuild at the thread's next turn. */
  async function storedVersion(session: SessionId, version: string): Promise<void> {
    try {
      await configVersions.set(session, version);
    } catch (error) {
      console.error(`genai-host: storing the config version of thread ${session} failed: ${String(error)}`);
    }
  }

  /** The session `start` creates, with `grants` bound to it; when either fails, no session and no grant stays. */
  async function grantedSession(grants: readonly ThreadGrant[], start: () => Promise<unknown>): Promise<SessionSummary> {
    let session: SessionSummary;
    try {
      session = (await start()) as SessionSummary;
    } catch (error) {
      await Promise.all(grants.map((grant) => grant.revoke()));
      throw error;
    }
    const engineSession = session.harnessSessionId as SessionId | undefined;
    // All settled before the cleanup, so no bind still under way outlives it
    const binds = await Promise.allSettled(grants.map((grant) => grant.bind(session.id, engineSession)));
    const failedBind = binds.find((bind) => bind.status === "rejected");
    if (failedBind === undefined) return session;
    // Deleted first: that revokes the bound grants by session, `revoke` drops the others by id
    await deleteUngrantedSession(session.id);
    await Promise.allSettled(grants.map((grant) => grant.revoke()));
    throw failedBind.reason;
  }

  /** A failure is only logged: the caller learns why the start failed. */
  async function deleteUngrantedSession(session: SessionId): Promise<void> {
    try {
      await callEngine("deleteSession", [session]);
    } catch (error) {
      console.error(`genai-host: deleting thread ${session}, started without its tools, failed: ${String(error)}`);
    }
  }

  /** What a new thread would start on, and why. */
  async function resolveRoute(request: Request): Promise<Response> {
    const body = await readJson(request);
    if (!isRecord(body) || typeof body.workspace !== "string") {
      throw new EngineError("invalid_input", "expected {workspace: string, role: string, deviations?: object, agent?: object}");
    }
    const { workspace, role, deviations } = body;
    const { place, agentRef } = await requestedPlace({ workspace, role, deviations, agent: body.agent });
    const { harness, model, thinking, worktree, serverTools, provenance, layers, version, agentName, issues = [] } = place;
    const agent = agentRef ? { ...agentRef, name: agentName! } : null;
    return Response.json({ harness, model, thinking: thinking ?? null, worktree, serverTools, provenance, layers, version, agent, issues });
  }

  async function listAgentsRoute(): Promise<Response> {
    const listed = await agents.list();
    return Response.json(listed.map(({ ref, ...agent }) => ({ ...ref, ...agent })));
  }

  const engineConnection = Object.fromEntries(
    CONNECTION_METHOD_NAMES.map((method) => [method, (...args: unknown[]) => callFromConnection(method, args)]),
  ) as unknown as EngineConnection;

  async function callFromConnection(method: string, args: unknown[]): Promise<unknown> {
    // The tool server delivers stored messages as soon as it runs, before the bridge got it
    if (PROCESS_STARTING_METHODS.has(method)) await toolsServed.promise;
    return loggedWhenSlow(method, () => callEngine(method, args));
  }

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
        const sent = ws.send(encodeJson(next.value));
        // Bun drops every message once 16 MiB wait for a slow reader: go on only when they are gone
        if (sent === SEND_WAITS) await new Promise<void>((resolve) => (stream.drained = resolve));
        // The close below makes the reader resume from its last cursor
        if (sent === SEND_DROPPED) break;
      }
    } catch (error) {
      const engineError = error instanceof EngineError ? error : new EngineError("unavailable", String(error));
      if (!stream.isClosed) sendError(ws, engineError);
    }
    if (!stream.isClosed) ws.close();
  }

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
      if (url.pathname === CALL_PATH) {
        if (request.method !== "POST") return methodNotAllowed();
        return answering(() => call(request));
      }
      if (url.pathname === RESOLVE_PATH) {
        if (request.method !== "POST") return methodNotAllowed();
        return answering(() => resolveRoute(request));
      }
      if (url.pathname === AGENTS_PATH) {
        if (request.method !== "GET") return methodNotAllowed();
        return answering(listAgentsRoute);
      }
      if (url.pathname === SKILLS_PATH || url.pathname.startsWith(`${SKILLS_PATH}/`)) {
        if (request.method !== "GET") return methodNotAllowed();
        const name = decodeURIComponent(url.pathname.slice(SKILLS_PATH.length + 1));
        return answering(async () => Response.json(name === "" ? await listSkills(skillLibrary) : await readSkill(name, skillLibrary)));
      }
      const image = IMAGE_PATH.exec(url.pathname);
      if (!image) return undefined;
      if (request.method !== "GET") return methodNotAllowed();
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
      drain: (ws) => ws.data.engineEvents.drained?.(),
      close: (ws) => {
        const stream = ws.data.engineEvents;
        stream.isClosed = true;
        stream.stop?.();
        stream.drained?.();
      },
    },

    connection: engineConnection,

    serveTools(tools, { records }) {
      const threadSetup = createThreadSetup({
        toolServer: tools.server,
        records,
        versions: configVersions,
        places: { rolesDirectory, globalPlaceFile },
        agents,
        factoryGrants,
        previewPin,
      });
      served = { tools, records, threadSetup };
      toolsServed.resolve();
      tools.started?.();
    },

    async close() {
      const open = connection;
      connection = undefined;
      const opened = await open?.catch(() => undefined);
      await opened?.close();
    },
  };
}

/** Logs `label` when it took long; `started` is a `performance.now()` time. */
export function warnWhenSlow(label: string, started: number, outcome: string | number): void {
  const elapsed = performance.now() - started;
  if (elapsed > SLOW_REQUEST_MS) console.warn(`genai-host: ${label} took ${(elapsed / 1000).toFixed(1)} s (${outcome})`);
}

/** Runs one engine call, records it and logs it when slow, never with its arguments: they hold user text. */
async function loggedWhenSlow(method: string, run: () => Promise<unknown>): Promise<unknown> {
  if (method === TURN_WAITING_METHOD) return run();
  const started = performance.now();
  let outcome = "ok";
  try {
    return await (MODEL_WAITING_METHODS.has(method) ? run() : measure("engine.call", method, run));
  } catch (error) {
    outcome = error instanceof EngineError ? error.code : "failed";
    throw error;
  } finally {
    warnWhenSlow(`engine call ${method}`, started, outcome);
  }
}

function sendError(ws: ServerWebSocket<EngineSocketData>, error: EngineError): void {
  ws.send(JSON.stringify({ type: "error", error: { code: error.code, message: error.message } }));
}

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
    ...(error.conflict ? { conflict: error.conflict } : {}),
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

function invoke(engine: Engine, method: string, args: unknown[]): Promise<unknown> {
  const operations = engine as unknown as Record<string, (...args: unknown[]) => Promise<unknown>>;
  return operations[method]!(...args);
}

/** The engine's arguments from their JSON forms: base64 image data becomes bytes. */
function decodeArguments(method: string, args: unknown[]): unknown[] {
  if (method === "send" || method === "sendOnce") return [args[0], withImageBytes(args[1]), ...args.slice(2)];
  return args;
}

function emptyDefinitionInput(request: Record<string, unknown>): Record<string, unknown> {
  if (typeof request.harness !== "string") {
    throw new EngineError("invalid_input", "createSession with role null needs a harness: no role defaults to take it from");
  }
  return { ...request, agent: EMPTY_DEFINITION };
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

/** JSON with every `Set` as an array and bytes as base64. */
function encodeJson(value: unknown): string {
  return JSON.stringify(value, (_key, field) => (field instanceof Set ? [...field] : field instanceof Uint8Array ? Buffer.from(field).toString("base64") : field));
}
