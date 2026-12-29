// Connects a program to the Pi service of a state dir, starting or replacing that service where needed, and gives it
// typed calls and event streams over one unix socket.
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
import { errorText } from "../values";

const SERVICE_MAIN = fileURLToPath(new URL("./service/main.ts", import.meta.url));
const SERVICE_START_TIMEOUT_MS = 15_000;
const SERVICE_EXIT_TIMEOUT_MS = 15_000;
const POLL_INTERVAL_MS = 25;
/** `ECONNRESET`: the service closed its socket before it accepted the connection. */
const NO_SERVICE_ERROR_CODES = new Set(["ENOENT", "ECONNREFUSED", "ECONNRESET"]);
const STATE_DIR_MODE = 0o700;

export type RunningServiceOnly = { waitMs: number };

export type OwnService = { environment: Record<string, string> };

/** By default a client starts a service that outlives it when none runs, and replaces an older idle one. */
export type ServiceOptions = {
  /** Never start or replace the service: wait up to `waitMs` for one another process starts, use an older one as it is. */
  runningServiceOnly?: RunningServiceOnly;
  /**
   * Replace an idle service started from other sources than this process, until the sources on disk change. For one
   * client per state dir: two from different checkouts would replace each other's service in turns.
   */
  replaceOutdatedSources?: boolean;
  /** A service this client starts ends with this process's group, and gets `environment` on top of this process's. */
  ownService?: OwnService;
};

/** Connects to the service of `launch.stateDir`. */
export async function connectService(launch: ServiceLaunch, options: ServiceOptions = {}): Promise<ServiceClient> {
  const { runningServiceOnly, replaceOutdatedSources, ownService } = options;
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

type ServiceTarget = {
  launch: ServiceLaunch;
  /** The methods a service must answer to count as current. */
  servedMethods: readonly string[];
  runningServiceOnly?: RunningServiceOnly;
  /** When set, the sources decide what counts as current, not protocol version and methods. */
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

  get service(): ServiceInfo {
    return this.connection.service;
  }

  /**
   * Reconnects first if needed. Rejects a method the service lacks: `outdated` when the service is older and busy,
   * `client_outdated` when it is newer than this client.
   */
  async call<Input, Output>(method: ServiceMethod<Input, Output>, input: NoInfer<Input>): Promise<Output> {
    if (!this.connection.isOpen || this.isMissing(method)) await this.refreshConnection();
    const { protocolVersion } = this.connection.service;
    const ownVersion = clientVersion(this.target);
    if (this.isMissing(method) && protocolVersion > ownVersion) {
      const reason = `The running Pi service (protocol ${protocolVersion}) no longer has method ${method}`;
      throw new EngineError("client_outdated", `${reason}, which this program (protocol ${ownVersion}) calls; restart it on the current version`);
    }
    return this.connection.call(method, input);
  }

  private isMissing(method: string): boolean {
    return !this.connection.service.methods.includes(method);
  }

  /** The scope's events after `from`, without it from this call on. Reconnects first if needed. */
  events(scope: EventScope, from?: Cursor): AsyncIterable<EngineEvent> {
    if (from === undefined) return this.eventsOnOpenConnection(scope);
    return { [Symbol.asyncIterator]: () => this.eventsOnOpenConnection(scope, from)[Symbol.asyncIterator]() };
  }

  /** Ends the open iterations; the service keeps running. */
  close(): Promise<void> {
    this.isClosed = true;
    return this.connection.close();
  }

  private eventsOnOpenConnection(scope: EventScope, from?: Cursor): AsyncIterable<EngineEvent> {
    // Subscribes at once: after a wait, events between the call and the subscription would be missed
    if (this.connection.isOpen) return this.connection.events(scope, from);
    return deferredEvents(this.refreshConnection().then(() => this.connection.events(scope, from)));
  }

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
  // An older service does not report its sessions dir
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

/** The connection to the service started instead; `null` while the old one runs a turn. */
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

/** Whether the service stops, at this request or already at another client's. */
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
    // Once the sources on disk changed, a service started from them would never match this process either
    return runsOtherSources && target.ownSourceFingerprint === sourceFingerprintOnDisk(target.launch);
  }
  const { protocolVersion, methods } = connection.service;
  const ownVersion = clientVersion(target);
  // A newer service lacks what it removed
  if (protocolVersion !== ownVersion) return protocolVersion < ownVersion;
  return target.servedMethods.some((method) => !methods.includes(method));
}

/** The protocol version this client speaks, and a service it starts. */
const clientVersion = (target: ServiceTarget): number => target.launch.protocolVersion ?? PROTOCOL_VERSION;

/** Per list of extra modules, kept since the sources may change on disk while this process runs. */
const ownSourceFingerprints = new Map<string, string>();

function takeOwnSourceFingerprint(launch: ServiceLaunch): string {
  const extraModulesKey = JSON.stringify(launch.extraModules ?? []);
  const fingerprint = ownSourceFingerprints.get(extraModulesKey) ?? sourceFingerprintOnDisk(launch);
  ownSourceFingerprints.set(extraModulesKey, fingerprint);
  return fingerprint;
}

/** Throws `unavailable` when a source cannot be read. */
function sourceFingerprintOnDisk(launch: ServiceLaunch): string {
  try {
    return readSourceFingerprint(launch.extraModules);
  } catch (error) {
    throw new EngineError("unavailable", `The sources of the Pi service cannot be read: ${errorText(error)}`);
  }
}

/** Stops the service and waits until its process is gone; returns at once when none runs or it is stopping already. */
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

  /** Connects and greets the service; rejects `unavailable` when it is stopping, else with the socket's error. */
  static async open(socketPath: string): Promise<ServiceConnection> {
    const socket = await connectSocket(socketPath);
    const connection = new ServiceConnection(socket);
    connection.serviceInfo = await connection.request(CORE_METHODS.hello, null);
    return connection;
  }

  get service(): ServiceInfo {
    if (this.serviceInfo === null) throw new Error("The Pi service connection has not greeted its service yet");
    return this.serviceInfo;
  }

  /** False once either side has closed or begun closing the connection. */
  get isOpen(): boolean {
    return !this.socket.destroyed && !this.socket.readableEnded && !this.socket.writableEnded;
  }

  /** Rejects `outdated` for a method the running service lacks. */
  call<Input, Output>(method: ServiceMethod<Input, Output>, input: NoInfer<Input>): Promise<Output> {
    if (!this.service.methods.includes(method)) {
      const reason = `The running Pi service (protocol ${this.service.protocolVersion}) has no method ${method}`;
      return Promise.reject(new EngineError("outdated", `${reason}; it is replaced once it runs no turn`));
    }
    return this.request(method, input);
  }

  /** The scope's events after `from`, without it from this call on. Each iteration is a subscription of its own. */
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

  /** Ends the open iterations; the service keeps running. */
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
      this.fail(id, new EngineError("invalid_input", errorText(error)));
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

/** The events of one iteration, buffered until they are asked for. */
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

  /** Ends the iteration at once and drops what is buffered. */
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

/** Waits up to `waitMs` for a service that another process starts. */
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

/** Starts services until one serves: one started while another is still stopping gives way. */
async function startService(target: ServiceTarget): Promise<ServiceConnection> {
  const paths = servicePaths(target.launch.stateDir);
  const deadline = Date.now() + SERVICE_START_TIMEOUT_MS;
  while (true) {
    const connection = await tryStartService(target, paths, deadline);
    if (connection !== null) return connection;
  }
}

/** Spawns a service and connects to whichever serves; `null` when the spawned one gave way to one that cannot be reached. */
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
    // One that lost the start race would take over the socket as soon as the winner stops
    if (!isSpawnedServing) await endProcess(child);
  }
}

/** Connects to whichever service listens first; `null` when `child` gave way and none does. */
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

/** Creates the state dir if needed; throws `unavailable` when that or opening the log fails. */
function openServiceLog(stateDir: string, log: string): number {
  try {
    mkdirSync(stateDir, { recursive: true, mode: STATE_DIR_MODE });
    return openSync(log, "a");
  } catch (error) {
    throw new EngineError("unavailable", `The Pi service cannot start in state dir ${stateDir}: ${errorText(error)}`);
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
  return new EngineError("unavailable", `The Pi service cannot be reached: ${errorText(error)}`);
}

function connectionClosed(): EngineError {
  return new EngineError("unavailable", "The connection to the Pi service is closed");
}
