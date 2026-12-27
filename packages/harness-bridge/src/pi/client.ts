// The client side of the Pi service: reaches the service of a `stateDir` (starting it detached when none runs), calls
// its methods and iterates its events over one unix socket connection.
// - A client with `runningServiceOnly` never starts or replaces a service, at its connect and at every reconnect: it
//   waits for one another client starts, then fails `unavailable`, and uses an older service as it is. A service lives
//   in the cgroup of the process that started it, so one that must not own it connects this way
// - A started service outlives this process: it runs in its own process group, its output goes to `service.log`
//   in the state dir, and it keeps the environment and `piCommand` of the client that started it
// - With `ownService` it starts in this process's group instead, so whoever ends that group ends the service too. Its Pi
//   processes have groups of their own: they end with the service's orderly stop, and after a kill by their closed stdin
//   and the systemd scope that `piProcess.ts` ties to the starter's unit
// - A start settles only once its process serves or is gone: one that lost a start race and still boots would take the
//   socket over as soon as the winner stops, and nobody would stop it
// - A service that is shutting down still owns its state dir, so one started meanwhile gives way and exits 0: the client
//   then starts another, until one serves or the start timeout passes
// - Replacement rule (contract `pi-engine-internals`): a service is older when its protocol version is lower or it
//   lacks a method this client serves (the session methods and every operation group's, the launch's extra groups
//   included: `servedMethods` of `wire/operations.ts`). A client meeting an older service asks it to stop and
//   starts its own; a busy service refuses and is used as it is. `ServiceClient` asks again at every call of a method
//   that service lacks: once it is idle the call goes to the new service (the old connection's open iterations end
//   `unavailable`, to be resumed from their cursor), until then the call rejects `outdated`.
//   A service serving another agent dir or sessions dir is refused `invalid_input`
// - With `replaceOutdatedSources` the source fingerprints decide instead of protocol version and methods: a service is
//   older when its fingerprint differs from this process's own (taken at its first connect with the option) and the
//   sources on disk are still this process's. Once they changed, this process replaces nothing: the tree may be half
//   updated or lack packages, and what it started would never match its own fingerprint. The replacement is left to a
//   client process started after the change; this one still starts a service when none runs
// - `events` without a cursor subscribes at the call, not at the first `next()`: "from now" is the call's now. Such a
//   subscription stays open on the service until it is iterated and ended or the connection closes
// - A connection the service closed is reconnected by the next `call` or `events` subscription, the latter
//   subscribing once the service is reached: "from now" is then that moment. Open iterations are not resumed
// - An iteration its consumer left (`return`) is done at once: events that arrived before are dropped, while one that
//   ends otherwise still yields them first
// - A frame that is no JSON closes the connection, as a lost connection does
// - A call carries the caller's performance trace (`currentTrace` of `perf`), if it has one
// - Failures arrive as the service's `EngineError`, rebuilt whole; a lost connection rejects its calls and open
//   iterations `unavailable`, while `close` ends the iterations as done
// - Every program that connects loads this file and what it imports, so it imports nothing of `service/`: it only names
//   `service/main.ts`, which it spawns
// Works with `wire/`, all it shares with the service: frames and method types, operations, paths, launch, fingerprint.
import { spawn, type ChildProcess } from "node:child_process";
import { closeSync, mkdirSync, openSync } from "node:fs";
import { createConnection, type Socket } from "node:net";
import { fileURLToPath } from "node:url";

import { EngineError, type Cursor, type EngineEvent } from "harness-bridge";
import { currentTrace } from "perf";

import { loadExtraModules } from "./extraModules";
import { servedMethods } from "./wire/operations";
import { defaultSessionsDir, servicePaths, type ServicePaths } from "./wire/paths";
import {
  CORE_METHODS,
  decodeEngineError,
  decodeFrameOrNull,
  encodeFrame,
  LineSplitter,
  PROTOCOL_VERSION,
  type ClientFrame,
  type EventScope,
  type ServiceFrame,
  type ServiceInfo,
  type ServiceMethod,
} from "./wire/protocol";
import type { ServiceLaunch } from "./wire/serviceLaunch";
import { readSourceFingerprint } from "./wire/sourceFingerprint";

const SERVICE_MAIN = fileURLToPath(new URL("./service/main.ts", import.meta.url));
const SERVICE_START_TIMEOUT_MS = 15_000;
const SERVICE_EXIT_TIMEOUT_MS = 15_000;
const POLL_INTERVAL_MS = 25;
/** `ECONNRESET`: the service closed its socket before it accepted the connection. */
const NO_SERVICE_ERROR_CODES = new Set(["ENOENT", "ECONNREFUSED", "ECONNRESET"]);
const STATE_DIR_MODE = 0o700;

/** For a client that only uses a service another client starts: how long it waits for one while none runs. */
export type RunningServiceOnly = { waitMs: number };

/**
 * For a client whose service is its own: one it starts runs in this process's group, so it ends with that group, and
 * gets `environment` on top of this process's.
 */
export type OwnService = { environment: Record<string, string> };

/**
 * Connects to the service of `launch.stateDir`, starting it or replacing an older idle one as needed; neither with
 * `runningServiceOnly`. With `replaceOutdatedSources` a service started from other sources than this process counts as
 * older, as long as the sources on disk are still this process's.
 */
export async function connectService(
  launch: ServiceLaunch,
  runningServiceOnly?: RunningServiceOnly,
  replaceOutdatedSources = false,
  ownService?: OwnService,
): Promise<ServiceClient> {
  const ownSourceFingerprint = replaceOutdatedSources ? takeOwnSourceFingerprint(launch) : undefined;
  const extras = await loadExtraModules(launch.extraModules ?? []);
  const target: ServiceTarget = {
    launch,
    servedMethods: servedMethods(extras.groups),
    runningServiceOnly,
    ownSourceFingerprint,
    ownService,
  };
  return new ServiceClient(target, await reachCurrentService(target));
}

/**
 * The service a client wants: how to start it, the methods it must answer to count as current, whether the client
 * only uses a running one, when sources decide what is current instead, the fingerprint of this process's own, and
 * whether a service it starts is its own.
 */
type ServiceTarget = {
  launch: ServiceLaunch;
  servedMethods: readonly string[];
  runningServiceOnly?: RunningServiceOnly;
  ownSourceFingerprint?: string;
  ownService?: OwnService;
};

/** A client's connection to the service of its state dir, moved to a newer service once the older one is idle. */
export class ServiceClient {
  private replacement: Promise<void> | null = null;
  private isClosed = false;

  constructor(
    private readonly target: ServiceTarget,
    private connection: ServiceConnection,
  ) {}

  /** What the service of the current connection reported. */
  get service(): ServiceInfo {
    return this.connection.service;
  }

  /**
   * Calls a method of the service, first reconnecting a connection the service closed (it stopped or was replaced by
   * another client). One an older busy service lacks rejects `outdated`.
   */
  async call<Input, Output>(method: ServiceMethod<Input, Output>, input: NoInfer<Input>): Promise<Output> {
    const isMethodMissing = !this.connection.service.methods.includes(method);
    if (!this.connection.isOpen || isMethodMissing) await this.refreshConnection();
    return this.connection.call(method, input);
  }

  /**
   * The scope's events after `from`, on the connection current when iteration starts; without `from` from this call
   * on, on the connection current now. A connection the service closed is reconnected first.
   */
  events(scope: EventScope, from?: Cursor): AsyncIterable<EngineEvent> {
    if (from === undefined) return this.eventsOnOpenConnection(scope);
    return { [Symbol.asyncIterator]: () => this.eventsOnOpenConnection(scope, from)[Symbol.asyncIterator]() };
  }

  /** Closes this connection only: its open iterations end, the service keeps running. */
  close(): Promise<void> {
    this.isClosed = true;
    return this.connection.close();
  }

  private eventsOnOpenConnection(scope: EventScope, from?: Cursor): AsyncIterable<EngineEvent> {
    // Subscribes at once: after a wait, events between the call and the subscription would be missed
    if (this.connection.isOpen) return this.connection.events(scope, from);
    return deferredEvents(this.refreshConnection().then(() => this.connection.events(scope, from)));
  }

  /** One attempt at a time, shared by the calls and subscriptions that wait for it. */
  private refreshConnection(): Promise<void> {
    this.replacement ??= this.tryRefresh().finally(() => (this.replacement = null));
    return this.replacement;
  }

  private async tryRefresh(): Promise<void> {
    if (this.isClosed) return;
    const newerConnection = this.connection.isOpen
      ? await this.replaceIfOlder(this.connection)
      : await reachCurrentService(this.target);
    if (newerConnection === null) return;
    if (this.isClosed) await newerConnection.close();
    else this.connection = newerConnection;
  }

  private async replaceIfOlder(connection: ServiceConnection): Promise<ServiceConnection | null> {
    if (!shouldReplaceService(connection, this.target)) return null;
    return replaceIdleService(connection, this.target);
  }
}

async function reachCurrentService(target: ServiceTarget): Promise<ServiceConnection> {
  const { launch } = target;
  const connection = await reachService(target);
  const { agentDir, sessionsDir = defaultSessionsDir(agentDir) } = connection.service;
  const wantedSessionsDir = launch.sessionsDir ?? defaultSessionsDir(launch.agentDir);
  if (agentDir !== launch.agentDir || sessionsDir !== wantedSessionsDir) {
    await connection.close();
    throw new EngineError(
      "invalid_input",
      `The Pi service of ${launch.stateDir} serves agent dir ${agentDir} with the sessions of ${sessionsDir}, ` +
        `not ${launch.agentDir} with those of ${wantedSessionsDir}`,
    );
  }
  try {
    if (!shouldReplaceService(connection, target)) return connection;
    return (await replaceIdleService(connection, target)) ?? connection;
  } catch (error) {
    await connection.close();
    throw error;
  }
}

/** Asks the service of `connection` to stop and reaches the one started instead; `null` while it runs a turn. */
async function replaceIdleService(
  connection: ServiceConnection,
  target: ServiceTarget,
): Promise<ServiceConnection | null> {
  const isStopping = await requestReplacement(connection);
  if (!isStopping) return null;
  await connection.closed;
  await waitForExit(connection.service.pid);
  return reachCurrentService(target);
}

/** Whether the service stops: at this request, or already at another client's, which closes the connection. */
async function requestReplacement(connection: ServiceConnection): Promise<boolean> {
  try {
    return (await connection.call(CORE_METHODS.replace, null)).replaced;
  } catch (error) {
    if (isNotServingError(error)) return true;
    throw error;
  }
}

function shouldReplaceService(connection: ServiceConnection, target: ServiceTarget): boolean {
  const mayReplace = target.runningServiceOnly === undefined;
  return mayReplace && isOlderService(connection, target);
}

function isOlderService(connection: ServiceConnection, target: ServiceTarget): boolean {
  if (target.ownSourceFingerprint !== undefined) {
    const runsOtherSources = connection.service.sourceFingerprint !== target.ownSourceFingerprint;
    return runsOtherSources && target.ownSourceFingerprint === sourceFingerprintOnDisk(target.launch);
  }
  const isOlderVersion = connection.service.protocolVersion < (target.launch.protocolVersion ?? PROTOCOL_VERSION);
  const lacksServedMethod = target.servedMethods.some((method) => !connection.service.methods.includes(method));
  return isOlderVersion || lacksServedMethod;
}

/** This process's own source fingerprint per list of extra modules: the sources may change on disk while it runs. */
const ownSourceFingerprints = new Map<string, string>();

function takeOwnSourceFingerprint(launch: ServiceLaunch): string {
  const extraModulesKey = JSON.stringify(launch.extraModules ?? []);
  const fingerprint = ownSourceFingerprints.get(extraModulesKey) ?? sourceFingerprintOnDisk(launch);
  ownSourceFingerprints.set(extraModulesKey, fingerprint);
  return fingerprint;
}

/** The fingerprint a service started now would report; throws `unavailable` when a source cannot be read. */
function sourceFingerprintOnDisk(launch: ServiceLaunch): string {
  try {
    return readSourceFingerprint(launch.extraModules);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new EngineError("unavailable", `The sources of the Pi service cannot be read: ${message}`);
  }
}

/**
 * Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
 * A service that is already stopping is not waited for: its process may still use `stateDir` afterwards.
 */
export async function stopService(stateDir: string): Promise<void> {
  let connection: ServiceConnection;
  try {
    connection = await ServiceConnection.open(servicePaths(stateDir).socket);
  } catch (error) {
    if (isNotServingError(error)) return;
    throw error;
  }
  await connection.call(CORE_METHODS.stop, null);
  await connection.closed;
  await waitForExit(connection.service.pid);
}

/** The events of an iterable that exists once `opening` resolves; a failed `opening` fails the iteration. */
function deferredEvents(opening: Promise<AsyncIterable<EngineEvent>>): AsyncIterable<EngineEvent> {
  // Nobody need ever iterate, and an unobserved rejection would end the process
  opening.catch(() => {});
  return {
    [Symbol.asyncIterator]() {
      const iterating = opening.then((events) => events[Symbol.asyncIterator]());
      iterating.catch(() => {});
      return {
        next: async () => (await iterating).next(),
        // Done at once: the consumer waits neither for the connection nor for its failure
        return: async () => {
          void iterating.then((iterator) => iterator.return?.()).catch(() => {});
          return { done: true, value: undefined };
        },
      };
    },
  };
}

/** One connection to a running service. */
export class ServiceConnection {
  /** Resolves once the connection is closed, by either side. */
  readonly closed: Promise<void>;
  private serviceInfo: ServiceInfo | null = null;
  private nextRequestId = 1;
  private isClosedByClient = false;
  private readonly pendingCalls = new Map<number, PendingCall>();
  private readonly openIterations = new Map<number, EventQueue>();

  private constructor(private readonly socket: Socket) {
    const lines = new LineSplitter();
    socket.setEncoding("utf8");
    socket.on("data", (chunk: string) => {
      for (const line of lines.push(chunk)) {
        const frame = decodeFrameOrNull<ServiceFrame>(line);
        if (frame === null) return void socket.destroy();
        this.receive(frame);
      }
    });
    // A socket error is always followed by `close`, which rejects what is pending `unavailable`.
    socket.on("error", () => {});
    this.closed = new Promise((resolve) =>
      socket.once("close", () => {
        this.finish();
        resolve();
      }),
    );
  }

  /**
   * Connects to the socket and greets the service; rejects with the socket's error when nothing listens, and
   * `unavailable` when the service is stopping.
   */
  static async open(socketPath: string): Promise<ServiceConnection> {
    const socket = await connectSocket(socketPath);
    const connection = new ServiceConnection(socket);
    connection.serviceInfo = await connection.request(CORE_METHODS.hello, null);
    return connection;
  }

  /** What the service reported when this connection greeted it. */
  get service(): ServiceInfo {
    if (this.serviceInfo === null) throw new Error("The Pi service connection has not greeted its service yet");
    return this.serviceInfo;
  }

  /** False once either side has closed or begun closing the connection. */
  get isOpen(): boolean {
    return !this.socket.destroyed && !this.socket.readableEnded && !this.socket.writableEnded;
  }

  /** Calls a method of the service; rejects `outdated` for one the running service lacks. */
  call<Input, Output>(method: ServiceMethod<Input, Output>, input: NoInfer<Input>): Promise<Output> {
    if (!this.service.methods.includes(method)) {
      const reason = `The running Pi service (protocol ${this.service.protocolVersion}) has no method ${method}`;
      return Promise.reject(new EngineError("outdated", `${reason}; it is replaced once it runs no turn`));
    }
    return this.request(method, input);
  }

  /**
   * The scope's events after `from`; each iteration is a subscription of its own. Without `from` the first one
   * subscribes at this call, so the events between the call and the first `next()` are not missed.
   */
  events(scope: EventScope, from?: Cursor): AsyncIterable<EngineEvent> {
    let subscribedAtCall = from === undefined ? this.subscribe(scope, from) : undefined;
    return {
      [Symbol.asyncIterator]: () => {
        const iterator = subscribedAtCall ?? this.subscribe(scope, from);
        subscribedAtCall = undefined;
        return iterator;
      },
    };
  }

  /** Closes this connection only: its open iterations end, the service keeps running. */
  async close(): Promise<void> {
    this.isClosedByClient = true;
    this.socket.end();
    await this.closed;
  }

  private request<Input, Output>(method: ServiceMethod<Input, Output>, input: NoInfer<Input>): Promise<Output> {
    const id = this.nextRequestId++;
    return new Promise((resolve, reject) => {
      this.pendingCalls.set(id, { resolve: resolve as (output: unknown) => void, reject });
      this.sendOrFail({ kind: "call", id, method, input, trace: currentTrace() }, id);
    });
  }

  private subscribe(scope: EventScope, from: Cursor | undefined): AsyncIterator<EngineEvent> {
    const id = this.nextRequestId++;
    const queue = new EventQueue();
    this.openIterations.set(id, queue);
    this.sendOrFail({ kind: "subscribe", id, scope, from }, id);
    return {
      next: () => queue.next(),
      return: async () => {
        if (this.openIterations.delete(id)) this.sendOrFail({ kind: "unsubscribe", id }, id);
        queue.discard();
        return { done: true, value: undefined };
      },
    };
  }

  private sendOrFail(frame: ClientFrame, id: number): void {
    if (this.socket.destroyed || this.socket.writableEnded) {
      this.fail(id, connectionClosed());
      return;
    }
    try {
      this.socket.write(encodeFrame(frame));
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      this.fail(id, new EngineError("invalid_input", message));
    }
  }

  private receive(frame: ServiceFrame): void {
    if (frame.kind === "event") {
      this.openIterations.get(frame.id)?.push(frame.event as EngineEvent);
      return;
    }
    if (frame.kind === "failure") {
      this.fail(frame.id, decodeEngineError(frame.error));
      return;
    }
    this.pendingCalls.get(frame.id)?.resolve(frame.output);
    this.pendingCalls.delete(frame.id);
  }

  private fail(id: number, error: EngineError): void {
    this.pendingCalls.get(id)?.reject(error);
    this.pendingCalls.delete(id);
    this.openIterations.get(id)?.finish(error);
    this.openIterations.delete(id);
  }

  private finish(): void {
    for (const pendingCall of this.pendingCalls.values()) pendingCall.reject(connectionClosed());
    this.pendingCalls.clear();
    for (const queue of this.openIterations.values()) queue.finish(this.isClosedByClient ? undefined : connectionClosed());
    this.openIterations.clear();
  }
}

type PendingCall = { resolve(output: unknown): void; reject(error: EngineError): void };

/** The events of one iteration, buffered until the consumer asks for them. */
class EventQueue {
  private buffered: EngineEvent[] = [];
  private waiting: PendingCall | null = null;
  private end: { error?: EngineError } | null = null;

  push(event: EngineEvent): void {
    if (this.end !== null) return;
    if (this.waiting === null) {
      this.buffered.push(event);
      return;
    }
    this.waiting.resolve({ done: false, value: event });
    this.waiting = null;
  }

  /** Ends the iteration once the buffered events are read: as done, or with `error`. */
  finish(error?: EngineError): void {
    if (this.end !== null) return;
    this.end = { error };
    if (this.waiting === null) return;
    if (error === undefined) this.waiting.resolve({ done: true, value: undefined });
    else this.waiting.reject(error);
    this.waiting = null;
  }

  /** Ends the iteration at once, as its consumer left it: what is still buffered is never read. */
  discard(): void {
    this.buffered = [];
    this.finish();
  }

  next(): Promise<IteratorResult<EngineEvent>> {
    const event = this.buffered.shift();
    if (event !== undefined) return Promise.resolve({ done: false, value: event });
    if (this.end?.error !== undefined) return Promise.reject(this.end.error);
    if (this.end !== null) return Promise.resolve({ done: true, value: undefined });
    return new Promise((resolve, reject) => (this.waiting = { resolve: resolve as (output: unknown) => void, reject }));
  }
}

async function reachService(target: ServiceTarget): Promise<ServiceConnection> {
  const { launch, runningServiceOnly } = target;
  if (runningServiceOnly !== undefined) return waitForRunningService(launch.stateDir, runningServiceOnly.waitMs);
  try {
    return await ServiceConnection.open(servicePaths(launch.stateDir).socket);
  } catch (error) {
    if (!isNotServingError(error)) throw asUnavailable(error);
    return startService(target);
  }
}

/** Connects to the service once one answers, also after one that is just stopping; rejects `unavailable` after `waitMs`. */
async function waitForRunningService(stateDir: string, waitMs: number): Promise<ServiceConnection> {
  const { socket } = servicePaths(stateDir);
  const deadline = Date.now() + waitMs;
  while (true) {
    try {
      return await ServiceConnection.open(socket);
    } catch (error) {
      if (!isNotServingError(error)) throw asUnavailable(error);
    }
    if (Date.now() >= deadline) {
      throw new EngineError("unavailable", `No Pi service of ${stateDir} was started by another process within ${waitMs} ms`);
    }
    await Bun.sleep(POLL_INTERVAL_MS);
  }
}

/** Starts services until one serves: a started one gives way while a stopping service still owns the state dir. */
async function startService(target: ServiceTarget): Promise<ServiceConnection> {
  const paths = servicePaths(target.launch.stateDir);
  const deadline = Date.now() + SERVICE_START_TIMEOUT_MS;
  while (true) {
    const connection = await tryStartService(target, paths, deadline);
    if (connection !== null) return connection;
  }
}

/**
 * Spawns the service, detached unless it is this client's own, and connects to it, or to the one that won a start race:
 * then the spawned one is ended.
 * `null` when the spawned one gave way to a service that cannot be reached.
 */
async function tryStartService(
  { launch, ownService }: ServiceTarget,
  paths: ServicePaths,
  deadline: number,
): Promise<ServiceConnection | null> {
  const logDescriptor = openServiceLog(paths.stateDir, paths.log);
  const child = spawn(process.execPath, [SERVICE_MAIN, JSON.stringify(launch)], {
    cwd: paths.stateDir,
    detached: ownService === undefined,
    env: { ...process.env, ...ownService?.environment },
    stdio: ["ignore", logDescriptor, logDescriptor],
  });
  closeSync(logDescriptor);
  child.unref();

  let servingPid: number | undefined;
  try {
    const connection = await connectOnceListening(child, paths, deadline);
    servingPid = connection?.service.pid;
    return connection;
  } finally {
    const isSpawnedServing = servingPid !== undefined && servingPid === child.pid;
    if (!isSpawnedServing) await endProcess(child);
  }
}

/**
 * Connects to whichever service listens first; `null` when `child` gave way and none does. Rejects `unavailable` when
 * `child` fails or `deadline` passes.
 */
async function connectOnceListening(
  child: ChildProcess,
  paths: ServicePaths,
  deadline: number,
): Promise<ServiceConnection | null> {
  let hasFailed = false;
  let hasGivenWay = false;
  child.once("error", () => (hasFailed = true));
  child.once("exit", (code) => {
    hasGivenWay = code === 0;
    hasFailed = !hasGivenWay;
  });

  while (!hasFailed && Date.now() < deadline) {
    const isLastAttempt = hasGivenWay;
    try {
      return await ServiceConnection.open(paths.socket);
    } catch (error) {
      if (!isNotServingError(error)) throw asUnavailable(error);
    }
    if (isLastAttempt) return null;
    await Bun.sleep(POLL_INTERVAL_MS);
  }
  const reason = hasFailed ? "failed to start" : `did not listen within ${SERVICE_START_TIMEOUT_MS} ms`;
  throw new EngineError("unavailable", `The Pi service of ${paths.stateDir} ${reason}; see ${paths.log}`);
}

async function endProcess(child: ChildProcess): Promise<void> {
  const hasExited = child.exitCode !== null || child.signalCode !== null;
  if (child.pid === undefined || hasExited) return;
  child.kill("SIGTERM");
  await waitForExit(child.pid);
}

/** Creates the state dir and opens the service's log for appending; rejects `unavailable` when either fails. */
function openServiceLog(stateDir: string, log: string): number {
  try {
    mkdirSync(stateDir, { recursive: true, mode: STATE_DIR_MODE });
    return openSync(log, "a");
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new EngineError("unavailable", `The Pi service cannot start in state dir ${stateDir}: ${message}`);
  }
}

function connectSocket(socketPath: string): Promise<Socket> {
  return new Promise((resolve, reject) => {
    const socket = createConnection(socketPath);
    socket.once("connect", () => {
      socket.off("error", reject);
      resolve(socket);
    });
    socket.once("error", reject);
  });
}

async function waitForExit(pid: number): Promise<void> {
  const deadline = Date.now() + SERVICE_EXIT_TIMEOUT_MS;
  while (isProcessAlive(pid)) {
    if (Date.now() > deadline) {
      throw new EngineError("unavailable", `The Pi service ${pid} did not exit within ${SERVICE_EXIT_TIMEOUT_MS} ms`);
    }
    await Bun.sleep(POLL_INTERVAL_MS);
  }
}

function isProcessAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === "EPERM";
  }
}

/** Whether nothing listens on the socket, or the service behind it is stopping. */
function isNotServingError(error: unknown): boolean {
  const isServiceStopping = error instanceof EngineError && error.code === "unavailable";
  return isServiceStopping || NO_SERVICE_ERROR_CODES.has((error as NodeJS.ErrnoException | null)?.code ?? "");
}

function asUnavailable(error: unknown): EngineError {
  if (error instanceof EngineError) return error;
  const message = error instanceof Error ? error.message : String(error);
  return new EngineError("unavailable", `The Pi service cannot be reached: ${message}`);
}

function connectionClosed(): EngineError {
  return new EngineError("unavailable", "The connection to the Pi service is closed");
}
