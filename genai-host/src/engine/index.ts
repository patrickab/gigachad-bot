/**
 * Engine bridge: serves harness-bridge's `Engine` to the backend over HTTP and WS.
 *
 * - Consumes: by default harness-bridge's Pi engine (`connectPi` on its default dirs) with the moved and frozen threads of
 *   the threads store (`piThreads.ts`, `threadsStore.ts`, contract pi-only-engine); tests pass their own `connect`
 * - Provides: `POST /engine/call`, `GET /engine/images/{imageId}`, `WS /engine/events` (contract engine-host-api);
 *   `POST /engine/resolve` (contract thread-config); `GET /engine/agents`, the agents a thread can be with their issues
 *   (contract thread-agents), which asks the engine only for the models agents name (`modelAliases.ts`); `GET /engine/skills` and `GET /engine/skills/{name}`, the user's
 *   skill library (`listSkills`, `readSkill`), which needs no engine; `server.ts` mounts them behind the full token and the Origin check
 *
 * Calls pass through unreshaped apart from the contract's JSON
 * forms: base64 image data in and out, `ReadonlySet` out as an array, `undefined` out as `null`. The engine connects on first
 * use; all threads share that connection. A failed call or event stream keeps it, whatever its code: closing it would fail
 * the other threads' calls and streams. Only a failed connect is tried anew on the next use; a lost socket is reopened by
 * the engine's client at the next call or event subscription. It never starts or replaces the
 * engine service, whose turns would end with genai-host's next restart: the keeper (`piService.ts`) does, and a call made
 * while no service runs waits for it.
 * Engine of its own (contract claimed-app): while `GIGACHAD_ENGINE_DIR` names an absolute folder, the bridge starts an engine
 * service of its own there instead, with the sessions of `<folder>/sessions` and the state of `<folder>/state`; logins,
 * models and settings stay those of Pi's agent dir. The service runs in genai-host's process group and must end with it:
 * whoever ends genai-host signals the group, as the previews do. Its Pi processes reach this genai-host's gateway. The
 * threads store holds the shared engine's threads, so it is not served there.
 * Every method passes through: a harness lacking a capability is refused `unsupported` by the engine itself. An error
 * body carries `capability`, `field` and `harness` when the `EngineError` has them.
 *
 * Role threads (contract thread-config): `createSession` with a `role` name and optional `deviations` starts on the
 * resolved place (`roleDefinition.ts`: global place file, `roles/<role>.role.md`, the workspace repository's project
 * place file, the deviations): its harness, model, thinking and definition; a top-level harness, model or thinking is
 * refused `invalid_input`. It stores the place's config version for the new thread; `deleteSession` forgets it.
 * `role: null` keeps the explicit form: the caller's harness, model and thinking, the empty definition.
 * An `agent` `{id, version?}` beside the role (`agents.ts`) adds that agent's layers above the project file; without a
 * version it is the agent's current one. An unknown agent is `not_found`, a broken one `invalid_input`; neither creates
 * a session. `role: null` takes no agent.
 * `POST /engine/resolve` `{workspace, role, deviations?, agent?}` answers a place read-only: what a new thread starts on and
 * why (provenance, layers, version), the agent used with its issues, and whether it asks for its own worktree (`worktree`, contract places-worktree:
 * the backend opens the workspace, this bridge never does); a place or role file problem is `invalid_input`.
 *
 * Tool server (contract gigachad-tool-server, "Threads get their tools"): once `serveTools` named genai-host's tool server,
 * `createSession` with a place listing `serverTools` issues the thread's grant, binds it to the new session or revokes
 * it when `createSession` fails; a failed bind also deletes the new session, which would run without its tools.
 * `deleteSession` revokes the thread's token. `connection` is this bridge's lazy connection as an `Engine` for the tool server and its tools: no second connection. It also serves `image` and `setAgent`,
 * which `POST /engine/call` refuses.
 *
 * Factory grants (contract thread-supervisor, section 3): a place listing `serverTools.factory` gets agent-factory's grant
 * through the `factory` CLI (`factoryGrants.ts`) the same way at `createSession`: issued before the engine call (a failed issue creates no session), bound to the new session with the Pi session id serving
 * it (contract factory-pi-engine), revoked by grant when the call fails. A successful `deleteSession` revokes by session only a thread this process bound a factory grant to.
 *
 * Preview model pin (contract preview-model-pin): while `GIGACHAD_PREVIEW_MODEL` is set (`../gateway/previewModel.ts`),
 * every `createSession`, every `setModel` naming a model or a thinking level and every model
 * the turn-start refresh applies reach the engine with the pinned model, unless the model the place or caller asks for was picked
 * in the preview; the harness stays as it would be. An idle thread on a model neither pinned nor picked moves to the pinned one
 * before a call that starts its process. A thinking level the model lacks becomes its nearest one (`threadSetup.ts`, `runnableThinking`).
 *
 * Own threads (contract own-threads): while `GIGACHAD_OWN_THREADS_FILE` is set, every engine call, through
 * `POST /engine/call` and `connection` alike, passes `ownThreads.ts`'s guard first: a change to a thread this genai-host did
 * not create is refused `conflict` before the refresh and the engine.
 *
 * Turn-start refresh: once `serveTools` also named the backend's thread
 * records, every `send`, `sendOnce`, `injectContext`, `runCommand` and `commands` (each may start the thread's agent process; `commands` lists them
 * from a short-lived one) first awaits `threadSetup.ts`'s refresh, also when the tool server calls them through
 * `connection`: the thread's place is resolved again and applied through `Engine.setAgent` only when its config
 * version changed. The refresh never fails the call. A definition reaches the engine only through `createSession` and
 * `setAgent`: genai-host reads none back and writes no engine-private file.
 *
 * Events socket (contract engine-events-resume): the cursor never travels in the URL, a `from` query is refused 400.
 * With `resume=1` the engine iteration starts only after the client's first frame `{type: "resume", from}`; an
 * invalid first frame gets an `invalid_input` error frame and a close. Without it the iteration starts at once from
 * now. Every other client frame is ignored. `server.ts` routes the engine sockets' frames to `websocket.message`.
 *
 * Slow calls: a call through `POST /engine/call` or `connection` that takes longer than `SLOW_REQUEST_MS` is logged once,
 * with its method and outcome and never its arguments, which hold user text. `server.ts` therefore leaves `CALL_PATH`
 * out of its own slow-request log. Each of these calls is also recorded as perf area `engine.call` under its method
 * (contract perf-records), but for `btw` and `handoff`: they wait for a model, which the Pi service records.
 * `awaitTurn` is neither logged nor recorded.
 *
 * Thread deletion (contract session-browser): each `deleteSession` that succeeded is told to the one listener
 * `onSessionDeleted` set, after the tokens were revoked: the tool host (`../tools/host.ts`) closes the thread's browser
 * session and ends its terminals there.
 */
import type { Server, ServerWebSocket, WebSocketHandler } from "bun";
import { isAbsolute, join } from "node:path";
import { EngineError, listSkills, readSkill, type AgentDefinition, type AgentRef, type AgentSource, type Engine, type ErrorCode, type LayerKind, type ResolvedPlace, type SessionId, type SessionSummary, type ThinkingLevel } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import type { RunningToolServer } from "harness-bridge/tools";
import { measure } from "perf";
import addresses from "../../../deploy/addresses.json";
import { gatewayTokenPath, loadToken } from "../auth.ts";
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

/**
 * Engine methods served by `POST /engine/call`: all but `events`, `image` and `close`, which have their own routes.
 * Typed as `Engine` keys so the types gate fails when the pinned harness-bridge lacks one.
 */
const CALLABLE_METHOD_NAMES: readonly (keyof Engine)[] = [
  "harnesses", "createSession", "getSession", "list", "search", "archive", "pin", "setVisibility", "rename", "send", "interrupt",
  "awaitTurn", "sessionUsage", "transcript", "contextUsage", "checkpoints", "rewind", "fork", "setModel", "commands", "runCommand",
  "pendingDialogs", "answerDialog", "deleteSession", "requireDeletable", "pendingMessages", "takeBackPending", "steerPending", "removeTurn", "contextBreakdown", "moveSession",
  "injectContext", "btw", "handoff", "sendOnce", "sentTurn",
];
const CALLABLE_METHODS: ReadonlySet<string> = new Set(CALLABLE_METHOD_NAMES);

/** Engine methods only genai-host's own code reaches, through `connection`: never served by `POST /engine/call`. */
const CONNECTION_ONLY_METHOD_NAMES: readonly (keyof Engine)[] = ["image", "setAgent"];
const CONNECTION_METHODS: ReadonlySet<string> = new Set([...CALLABLE_METHOD_NAMES, ...CONNECTION_ONLY_METHOD_NAMES]);

/** Waits for a turn to end by design, so its duration says nothing about a stall. */
const TURN_WAITING_METHOD: keyof Engine = "awaitTurn";

/** Wait for a model, which the Pi service records as `model.call`: an `engine.call` record would hold model time. */
const MODEL_WAITING_METHODS: ReadonlySet<string> = new Set(["btw", "handoff"]);

/** A request or engine call answered slower than this is logged, so a stall names its route or method. */
const SLOW_REQUEST_MS = 5_000;

/** The definition `role: null` stands for. */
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

/**
 * The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
 * engine iteration, `drained` goes on with a relay that waits for the reader.
 */
export type EngineSocketData = {
  engineEvents: { scope: EventScope; isAwaitingResume: boolean; stop?: () => void; drained?: () => void; isClosed: boolean };
};

type SocketUpgrader = Pick<Server<EngineSocketData>, "upgrade">;

export type EngineBridge = {
  /** Answer `/engine/call` and `/engine/images/*`, undefined for any other path. */
  handle(request: Request, url: URL): Promise<Response | undefined>;
  /** Upgrade an `/engine/events` request; undefined once upgraded. */
  upgrade(request: Request, url: URL, server: SocketUpgrader): Response | undefined;
  websocket: Pick<WebSocketHandler<EngineSocketData>, "open" | "message" | "drain" | "close">;
  /**
   * The bridge's connection as an `Engine`: each call connects on first use, and again after connecting failed.
   * Only the methods of `POST /engine/call` and `image`; `events`, `capabilities` and `close` are absent.
   */
  connection: Engine;
  /**
   * Issue, bind and revoke threads' tool grants on `server` from now on; with `setup`, refresh role threads' place
   * from their backend `records` before a call that may start their agent process.
   */
  serveTools(server: RunningToolServer, setup?: { records: ThreadRecords }): void;
  /** Learn each session `deleteSession` deleted, from now on; a later listener replaces the earlier one. */
  onSessionDeleted(listener: (session: SessionId) => void): void;
  close(): Promise<void>;
};

/** What a request says of a thread's place; the unchecked fields are checked when the place is resolved. */
type PlaceRequest = { workspace: string; role: unknown; deviations: unknown; agent: unknown };

/** What `ServerWebSocket.send` answers besides the bytes sent. */
const SEND_WAITS = -1;
const SEND_DROPPED = 0;

/** How long a call waits for the keeper to bring the engine service back; below the backend's 10 s request timeout. */
const ENGINE_SERVICE_WAIT_MS = 8_000;

/** The Pi engine with the threads store's moved and frozen threads, read afresh on each connect. */
async function connectPiThreads(): Promise<Engine> {
  const pi = await connectPi({ runningServiceOnly: { waitMs: ENGINE_SERVICE_WAIT_MS } });
  return new PiThreadsEngine({ pi, store: openThreadsStore() });
}

/** Where this genai-host listens: its server binds it, and an engine of its own calls its gateway there. */
export function listenAddress(): { hostname: string; port: number } {
  const { host, port } = addresses.development.genaiHost;
  return {
    hostname: process.env.GENAI_HOST_BIND_HOST ?? host,
    port: Number(process.env.GENAI_HOST_PORT || port),
  };
}

/**
 * The Pi engine whose service and sessions lie in `directory`, started on connect when it does not run;
 * `perfInstance` turns on the service's perf recording.
 */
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

/**
 * A bridge over `connect`, called lazily on first use and again after it failed;
 * roles are read from `rolesDirectory`; `globalPlaceFile` is the global place file (undefined: harness-bridge's default, null: none);
 * `previewPin` decides the model of every thread start and model change, with a thinking level it has (default: this genai-host's, null: none);
 * `factoryGrants` holds agent-factory's grants; `configVersions` each thread's last applied config version
 * (default: in memory); `ownThreadsFile` lists the only threads that may be changed (unset or empty: every thread may);
 * `engineDirectory` holds an engine of this genai-host's own (unset or empty: the machine's shared one), which the default `connect` reaches;
 * `skillLibrary`, `agentsDirectory` and `promptsDirectory` are the folders of the user's skills, agents and the prompts
 * agents name (default: harness-bridge's); `installed` is the source of the installed agents (default: the machine's
 * library). `connectorLayer` gives agents the connectors they name. `perfInstance` is handed to an engine of its own.
 */
export interface EngineBridgeOptions {
  connect?: () => Promise<Engine>;
  rolesDirectory?: string;
  globalPlaceFile?: string | null;
  previewPin?: PreviewPin | null;
  factoryGrants?: FactoryGrants;
  configVersions?: ConfigVersions;
  ownThreadsFile?: string;
  engineDirectory?: string;
  skillLibrary?: string;
  agentsDirectory?: string;
  promptsDirectory?: string;
  installed?: AgentSource;
  connectorLayer?: LayerKind;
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
  const placeOptions: PlaceOptions = { rolesDirectory, globalPlaceFile };
  let connection: Promise<Engine> | undefined;
  let toolServer: RunningToolServer | undefined;
  let threadSetup: ThreadSetup | undefined;
  let sessionDeleted: ((session: SessionId) => void) | undefined;
  const agents = createThreadAgents({
    agentsDirectory,
    promptsDirectory,
    skillLibrary,
    installed,
    connectorLayer,
    engine,
    // Asked at each resolution: the tool server starts after this bridge
    serverTools: () => (toolServer ? { [toolServer.name]: toolServer.toolNames } : {}),
  });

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
    const result = await loggedWhenSlow(method, () => (method === "createSession" ? createSession(args) : callEngine(method, args)));
    return new Response(encodeJson({ result: result ?? null }), { headers: { "content-type": "application/json" } });
  }

  /** `input` on the model the pin lets `requested` run on, with a thinking level that model has; unchanged without a pin. */
  async function withPinnedModel(input: Record<string, unknown>, requested = input.model): Promise<Record<string, unknown>> {
    if (previewPin === undefined) return input;
    const model = await previewPin.runs(requested);
    const { thinking: requestedThinking, ...unchanged } = input;
    const thinking = await runnableThinking(await engine(), model, requestedThinking as ThinkingLevel | undefined);
    return { ...unchanged, model, ...(thinking === undefined ? {} : { thinking }) };
  }

  /** A `setModel` naming a model or a level asks for the model the pin allows and a level it has; other calls pass unchanged. */
  async function pinnedArguments(method: string, args: unknown[]): Promise<unknown[]> {
    const change = args[1];
    const isModelOrThinkingChange =
      method === "setModel" && isRecord(change) && (change.model !== undefined || change.thinking !== undefined);
    if (previewPin === undefined || !isModelOrThinkingChange) return args;
    // A change of the level alone stays on the thread's model
    const requested = change.model ?? (await (await engine()).getSession(args[0] as SessionId)).model;
    return [args[0], await withPinnedModel(change, requested), ...args.slice(2)];
  }

  /** Refresh the setup of the thread a process-starting call names; any other call, and a frozen thread, passes at once. */
  async function refreshedBeforeStart(connected: Engine, method: string, args: unknown[]): Promise<void> {
    const session = args[0];
    if (!threadSetup || !PROCESS_STARTING_METHODS.has(method) || typeof session !== "string") return;
    if (connected instanceof PiThreadsEngine && (await connected.isFrozen(session as SessionId))) return;
    await threadSetup.refresh(connected, session as SessionId);
  }

  /**
   * Move the idle thread a call is about to run a model on to the pinned one, unless its model was picked: it may be older than the pin. A failure fails the
   * call. `commands` runs no model and leaves the thread as it is. A running thread keeps its model, also for a message queued
   * behind that turn: only a turn started before the pin can be on another one.
   */
  async function pinnedBeforeStart(connected: Engine, method: string, args: unknown[]): Promise<void> {
    const session = args[0];
    if (previewPin === undefined || method === "commands" || !PROCESS_STARTING_METHODS.has(method) || typeof session !== "string") return;
    const { model, status, thinking } = await connected.getSession(session as SessionId);
    if (status === "running" || model === (await previewPin.runs(model))) return;
    const change = await withPinnedModel(thinking === null ? {} : { thinking }, model);
    await connected.setModel(session as SessionId, change as Parameters<Engine["setModel"]>[1]);
  }

  /** Call an engine method for `/engine/call` or `connection`: behind the own-threads guard, after the turn-start refresh. */
  async function reachEngine(method: string, args: unknown[]): Promise<unknown> {
    const run = async () => {
      const connected = await engine();
      await refreshedBeforeStart(connected, method, args);
      await pinnedBeforeStart(connected, method, args);
      return invoke(connected, method, args);
    };
    return ownThreadsGuard ? ownThreadsGuard({ method, args, engine, run }) : run();
  }

  async function callEngine(method: string, args: unknown[]): Promise<unknown> {
    const result = await reachEngine(method, decodeArguments(method, await pinnedArguments(method, args)));
    if (method === "deleteSession") {
      await toolServer?.revoke(args[0] as SessionId);
      await factoryGrants.revokeSession(args[0] as SessionId);
      await configVersions.delete(args[0] as SessionId).catch((error: unknown) => {
        console.error(`genai-host: forgetting the config version of deleted thread ${String(args[0])} failed: ${String(error)}`);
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
    const { role, deviations, agent: agentInput, ...request } = input;
    const start = (sessionInput: Record<string, unknown>) => async () =>
      reachEngine("createSession", [await withPinnedModel(sessionInput), ...args.slice(1)]);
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
    const { agent, grants } = await grantedAgent(await placeSetup(place, toolServer), role as string, toolServer, factoryGrants);
    const { harness, model, thinking } = place;
    const sessionInput = { ...request, harness, model, ...(thinking === undefined ? {} : { thinking }), agent };
    const session = await grantedSession(grants, start(sessionInput));
    await storedVersion(session.id, place.version);
    return session;
  }

  /** The place a request names, and the ref of its agent. */
  async function requestedPlace(request: PlaceRequest): Promise<{ place: ResolvedPlace; agentRef: AgentRef | undefined }> {
    const agentRef = await requestedAgent(request.agent, agents);
    const agent = agentRef && { ref: agentRef, registry: agents };
    const place = await resolveThreadPlace(request.workspace, request.role, parseDeviations(request.deviations), placeOptions, agent);
    return { place, agentRef };
  }

  /** Store a new thread's config version; a failure only costs one rebuild at the thread's next turn. */
  async function storedVersion(session: SessionId, version: string): Promise<void> {
    try {
      await configVersions.set(session, version);
    } catch (error) {
      console.error(`genai-host: storing the config version of thread ${session} failed: ${String(error)}`);
    }
  }

  /** The session `start` creates, with `grants` bound to it; when `start` or a bind fails they are revoked and no session stays. */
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

  /** Delete a new session that got no tools; a failure is logged, the caller learns why the start failed. */
  async function deleteUngrantedSession(session: SessionId): Promise<void> {
    try {
      await callEngine("deleteSession", [session]);
    } catch (error) {
      console.error(`genai-host: deleting thread ${session}, started without its tools, failed: ${String(error)}`);
    }
  }

  /** `POST /engine/resolve`: the place of a thread with `role`, `deviations` and `agent` in `workspace`, read-only. */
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

  /** `GET /engine/agents`: the agents a thread can be. */
  async function listAgentsRoute(): Promise<Response> {
    const listed = await agents.list();
    return Response.json(listed.map(({ ref, ...agent }) => ({ ...ref, ...agent })));
  }

  const lazyEngine = new Proxy({} as Engine, {
    get(_target, method) {
      const isServed = typeof method === "string" && CONNECTION_METHODS.has(method);
      if (!isServed) return undefined;
      return (...args: unknown[]) => loggedWhenSlow(method, () => reachEngine(method, args));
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
      if (url.pathname === CALL_PATH) {
        if (request.method !== "POST") return Response.json({ error: "method_not_allowed" }, { status: 405 });
        return answering(() => call(request));
      }
      if (url.pathname === RESOLVE_PATH) {
        if (request.method !== "POST") return Response.json({ error: "method_not_allowed" }, { status: 405 });
        return answering(() => resolveRoute(request));
      }
      if (url.pathname === AGENTS_PATH) {
        if (request.method !== "GET") return Response.json({ error: "method_not_allowed" }, { status: 405 });
        return answering(listAgentsRoute);
      }
      if (url.pathname === SKILLS_PATH || url.pathname.startsWith(`${SKILLS_PATH}/`)) {
        if (request.method !== "GET") return Response.json({ error: "method_not_allowed" }, { status: 405 });
        const name = decodeURIComponent(url.pathname.slice(SKILLS_PATH.length + 1));
        return answering(async () => Response.json(name === "" ? await listSkills(skillLibrary) : await readSkill(name, skillLibrary)));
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
      drain: (ws) => ws.data.engineEvents.drained?.(),
      close: (ws) => {
        const stream = ws.data.engineEvents;
        stream.isClosed = true;
        stream.stop?.();
        stream.drained?.();
      },
    },

    connection: lazyEngine,

    serveTools(server, setup) {
      toolServer = server;
      if (!setup) return;
      placeOptions.hasPlugins = (workspace) => setup.records.hasPlugins(workspace);
      threadSetup = createThreadSetup({
        toolServer: server,
        records: setup.records,
        versions: configVersions,
        places: placeOptions,
        agents,
        factoryGrants,
        previewPin,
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

/** Log `label` when it took longer than `SLOW_REQUEST_MS` since `started`, a `performance.now()` time. */
export function warnWhenSlow(label: string, started: number, outcome: string | number): void {
  const elapsed = performance.now() - started;
  if (elapsed > SLOW_REQUEST_MS) console.warn(`genai-host: ${label} took ${(elapsed / 1000).toFixed(1)} s (${outcome})`);
}

/** Run one engine call, record it unless it waits for a model, and log it when slow, never with its arguments. */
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
  if (method === "send" || method === "sendOnce") return [args[0], withImageBytes(args[1]), ...args.slice(2)];
  return args;
}

/** `createSession`'s input for `role: null`: the caller's harness, model and thinking with the empty definition. */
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

/** JSON with every `Set` as an array. */
function encodeJson(value: unknown): string {
  return JSON.stringify(value, (_key, field) => (field instanceof Set ? [...field] : field instanceof Uint8Array ? Buffer.from(field).toString("base64") : field));
}
