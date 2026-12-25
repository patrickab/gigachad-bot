// The Pi service: one long-lived process per `stateDir` that answers its clients over a unix socket and owns the
// durable event log. It holds no session logic: the service modules (`main.ts`) register their methods, append their
// events, report whether a turn runs and clean up at the stop through the `ServiceApi` handed to them.
// - One service per state dir: it holds the state dir's ownership lock (`claimOwnership`) from before it touches the
//   socket until its shutdown is complete, so an ending service never removes its successor's socket. A service that
//   finds the lock held gives way ("already_running"), also while the holder only shuts down: the client starts another
// - The lock is a listening abstract unix socket (Linux only): the kernel frees it when the process dies, however it
//   dies. The Pi processes a service starts do not inherit it
// - A socket file nobody listens on (a crashed service's) is removed and taken over by the lock's holder
// - Only the user reaches the socket (mode 0600) and a state dir the service creates (0700). The process umask stays
//   as inherited, since the Pi processes the service starts write the user's workspaces with it
// - Every write to a session file runs inside `withSessionWriter` of that session (`writerLock.ts`); given the session
//   on disk it first refuses `conflict` / `open_elsewhere` when a Pi outside the service holds it
// - Frames arriving before every module is registered wait for them, so a client never sees a partial method set
// - A frame that is no JSON closes only the connection that sent it
// - A method's `EngineError` reaches the client whole; any other failure is logged and answered `unavailable`
// - Closing a connection ends its event subscriptions; the service keeps running until `service.stop`,
//   a successful `service.replace` or SIGTERM
// Works with `protocol.ts` (frames, core methods), `eventLog.ts` and `paths.ts`; started by `main.ts`.
import { createHash } from "node:crypto";
import { chmodSync, mkdirSync, realpathSync, rmSync } from "node:fs";
import { createConnection, createServer, type Server, type Socket } from "node:net";

import { EngineError, type Cursor, type LiveEvent, type SessionId } from "harness-bridge";

import { EventLog, type LoggedEvent } from "./eventLog";
import { servicePaths, type ServicePaths } from "./paths";
import {
  CORE_METHODS,
  decodeFrameOrNull,
  encodeEngineError,
  encodeFrame,
  LineSplitter,
  type ClientFrame,
  type ServiceFrame,
  type ServiceInfo,
} from "./protocol";
import { SessionWriterLocks, type WriterTarget } from "./writerLock";

export type ServiceSettings = {
  /** Resolved path of the agent dir whose sessions the service serves. */
  agentDir: string;
  /** Resolved path of the service's own state. */
  stateDir: string;
  /** Argv that runs Pi, without Pi's own arguments. */
  piCommand: string[];
  /** Where the machine's processes are read before each session write; default `/proc`. Tests pass one without processes. */
  processDirectory?: string;
};

/** How a client starts a service: its settings plus what tests add. */
export type ServiceLaunch = ServiceSettings & {
  /**
   * Absolute paths of modules whose default export is a `ServiceModule` or an operation group (`sessionMethods.ts`),
   * registered after the built-in ones.
   */
  extraModules?: string[];
  /** The protocol version the service reports; tests set an older one to see it replaced. */
  protocolVersion?: number;
};

export type MethodHandler<Input, Output> = (input: Input) => Output | Promise<Output>;

/** What session code gets inside the service. */
export type ServiceApi = ServiceSettings & {
  /** Makes `name` callable by clients; a name registered twice throws. */
  registerMethod<Input, Output>(name: string, handler: MethodHandler<Input, Output>): void;
  /** Stores `event` durably and delivers it to every subscriber of its scopes. */
  appendEvent(event: LoggedEvent): void;
  /** The position of now in the session's events: a subscription from it misses none appended after this call. */
  currentCursor(session: SessionId): Cursor;
  /** Delivers the live value `event` to the session's subscribers, now and as they join; never stored. */
  publishLive(session: SessionId, event: LiveEvent): void;
  /** Ends every live value of the session. */
  clearLive(session: SessionId): void;
  /**
   * Runs `write` holding the session's writer lock: the one way session code writes a session file. A session on disk
   * is first checked for a Pi outside the service holding it; a run under way and a bare id (file not written yet)
   * are not. Naming the file, as all but a bare id do, counts the write as the service's own.
   */
  withSessionWriter<Result>(session: WriterTarget, write: () => Result | Promise<Result>): Promise<Result>;
  /** `isBusy` answers whether a turn runs; a busy service is not replaced by a newer client. */
  addBusyCheck(isBusy: () => boolean): void;
  /** Runs once when the service stops, before its connections close. */
  onStop(cleanup: () => void | Promise<void>): void;
};

export type ServiceModule = (service: ServiceApi) => void | Promise<void>;

export type RunningService = {
  /** Resolves once the service has stopped, closed its socket and given up the state dir. */
  stopped: Promise<void>;
  stop(): Promise<void>;
};

const CONNECTION_CLOSE_GRACE_MS = 1000;
const PRIVATE_DIRECTORY_MODE = 0o700;
const PRIVATE_SOCKET_MODE = 0o600;

/**
 * Starts the service of `settings.stateDir`, or answers "already_running" when another one serves it. It reports
 * `sourceFingerprint` to its clients.
 */
export async function runService(
  settings: ServiceSettings,
  modules: ServiceModule[],
  protocolVersion: number,
  sourceFingerprint?: string,
): Promise<RunningService | "already_running"> {
  const paths = servicePaths(settings.stateDir);
  mkdirSync(paths.stateDir, { recursive: true, mode: PRIVATE_DIRECTORY_MODE });
  const ownership = await claimOwnership(paths.stateDir);
  if (ownership === null) return "already_running";
  const server = createServer();
  if (!(await claimSocket(server, paths.socket))) {
    ownership.close();
    return "already_running";
  }
  chmodSync(paths.socket, PRIVATE_SOCKET_MODE);

  const service = new PiService(settings, paths, server, ownership, protocolVersion, sourceFingerprint);
  for (const module of modules) await module(service.api);
  service.markReady();
  return { stopped: service.stopped, stop: () => service.stop() };
}

class PiService {
  readonly api: ServiceApi;
  readonly stopped: Promise<void>;
  private readonly methods = new Map<string, MethodHandler<unknown, unknown>>();
  private readonly busyChecks: (() => boolean)[] = [];
  private readonly stopCallbacks: (() => void | Promise<void>)[] = [];
  private readonly connections = new Set<Socket>();
  private readonly eventLog: EventLog;
  private readonly writerLocks: SessionWriterLocks;
  private readonly ready: Promise<void>;
  private resolveReady!: () => void;
  private resolveStopped!: () => void;
  private stopping: Promise<void> | null = null;

  constructor(
    settings: ServiceSettings,
    private readonly paths: ServicePaths,
    private readonly server: Server,
    private readonly ownership: Server,
    private readonly protocolVersion: number,
    private readonly sourceFingerprint: string | undefined,
  ) {
    this.eventLog = EventLog.open(paths.events);
    this.eventLog.removeIdleSessionLogs();
    this.writerLocks = new SessionWriterLocks(settings.piCommand, paths.ownWrites, settings.processDirectory);
    this.ready = new Promise((resolve) => (this.resolveReady = resolve));
    this.stopped = new Promise((resolve) => (this.resolveStopped = resolve));
    this.api = {
      ...settings,
      registerMethod: (name, handler) => this.registerMethod(name, handler as MethodHandler<unknown, unknown>),
      appendEvent: (event) => this.eventLog.append(event),
      currentCursor: (session) => this.eventLog.currentCursor({ session }),
      publishLive: (session, event) => this.eventLog.publish(session, event),
      clearLive: (session) => this.eventLog.clearLive(session),
      withSessionWriter: (session, write) => this.writerLocks.withWriter(session, write),
      addBusyCheck: (isBusy) => this.busyChecks.push(isBusy),
      onStop: (cleanup) => this.stopCallbacks.push(cleanup),
    };
    this.registerCoreMethods(settings);
    server.on("connection", (socket) => this.accept(socket));
  }

  markReady(): void {
    this.resolveReady();
  }

  stop(): Promise<void> {
    this.stopping ??= this.shutDown();
    return this.stopping;
  }

  private registerCoreMethods(settings: ServiceSettings): void {
    this.registerMethod(CORE_METHODS.hello, (): ServiceInfo => {
      if (this.stopping !== null) throw new EngineError("unavailable", "The Pi service is stopping");
      return {
        protocolVersion: this.protocolVersion,
        pid: process.pid,
        agentDir: settings.agentDir,
        methods: [...this.methods.keys()],
        sourceFingerprint: this.sourceFingerprint,
      };
    });
    this.registerMethod(CORE_METHODS.replace, () => {
      const isBusy = this.busyChecks.some((check) => check());
      if (!isBusy) this.stopAfterReply();
      return { replaced: !isBusy };
    });
    this.registerMethod(CORE_METHODS.stop, () => {
      this.stopAfterReply();
      return { stopped: true };
    });
  }

  private registerMethod(name: string, handler: MethodHandler<unknown, unknown>): void {
    if (this.methods.has(name)) throw new Error(`The Pi service method ${name} is registered twice`);
    this.methods.set(name, handler);
  }

  /** Lets the answer being sent leave first: a closing connection flushes what was written before it. */
  private stopAfterReply(): void {
    setImmediate(() => void this.stop());
  }

  private accept(socket: Socket): void {
    this.connections.add(socket);
    socket.setEncoding("utf8");
    const lines = new LineSplitter();
    const subscriptions = new Map<number, () => void>();
    socket.on("data", (chunk: string) => {
      for (const line of lines.push(chunk)) {
        const frame = decodeFrameOrNull<ClientFrame>(line);
        if (frame === null) {
          console.error("Pi service connection sent a frame that is no JSON: closing it");
          return void socket.destroy();
        }
        void this.handle(socket, subscriptions, frame);
      }
    });
    socket.on("error", (error) => console.error(`Pi service connection failed: ${error.message}`));
    socket.on("close", () => {
      for (const unsubscribe of subscriptions.values()) unsubscribe();
      this.connections.delete(socket);
    });
  }

  private async handle(socket: Socket, subscriptions: Map<number, () => void>, frame: ClientFrame): Promise<void> {
    await this.ready;
    if (frame.kind === "call") return this.call(socket, frame);
    if (frame.kind === "unsubscribe") {
      subscriptions.get(frame.id)?.();
      subscriptions.delete(frame.id);
      return;
    }
    try {
      const deliver = (event: unknown) => send(socket, { kind: "event", id: frame.id, event });
      subscriptions.set(frame.id, this.eventLog.subscribe(frame.scope, frame.from, deliver));
    } catch (error) {
      send(socket, { kind: "failure", id: frame.id, error: encodeEngineError(asEngineError(error, "events")) });
    }
  }

  private async call(socket: Socket, frame: Extract<ClientFrame, { kind: "call" }>): Promise<void> {
    try {
      const handler = this.methods.get(frame.method);
      if (handler === undefined) throw new EngineError("unavailable", `The Pi service has no method ${frame.method}`);
      const output = await handler(frame.input);
      send(socket, { kind: "result", id: frame.id, output });
    } catch (error) {
      send(socket, { kind: "failure", id: frame.id, error: encodeEngineError(asEngineError(error, frame.method)) });
    }
  }

  /** Gives up the state dir last: until then no other service opens its files or listens on its socket. */
  private async shutDown(): Promise<void> {
    this.server.close();
    rmSync(this.paths.socket, { force: true });
    for (const cleanup of this.stopCallbacks) {
      await Promise.resolve()
        .then(cleanup)
        .catch((error: unknown) => console.error("A Pi service stop callback failed:", error));
    }
    await Promise.all([...this.connections].map(closeConnection));
    this.ownership.close();
    this.resolveStopped();
  }
}

function send(socket: Socket, frame: ServiceFrame): void {
  if (!socket.destroyed) socket.write(encodeFrame(frame));
}

function asEngineError(error: unknown, method: string): EngineError {
  if (error instanceof EngineError) return error;
  console.error(`The Pi service method ${method} failed:`, error);
  const message = error instanceof Error ? error.message : String(error);
  return new EngineError("unavailable", `The Pi service failed in ${method}: ${message}`);
}

function closeConnection(socket: Socket): Promise<void> {
  return new Promise((resolve) => {
    const forceClose = setTimeout(() => socket.destroy(), CONNECTION_CLOSE_GRACE_MS);
    socket.once("close", () => {
      clearTimeout(forceClose);
      resolve();
    });
    socket.end();
  });
}

/** The lock that makes this process the only service of `stateDir` until it is closed; null when another holds it. */
async function claimOwnership(stateDir: string): Promise<Server | null> {
  const stateDirHash = createHash("sha256").update(realpathSync(stateDir)).digest("hex");
  const lock = createServer((socket) => socket.destroy());
  const isClaimed = await tryListen(lock, `\0harness-bridge-pi:${stateDirHash}`);
  return isClaimed ? lock : null;
}

/**
 * Listens on `socketPath`, removing a stale socket file first. Only for the ownership's holder; one still listening
 * then is a service the lock does not reach (from before the lock, or in another network namespace) and keeps the path.
 */
async function claimSocket(server: Server, socketPath: string): Promise<boolean> {
  if (await tryListen(server, socketPath)) return true;
  if (await isSomeoneListening(socketPath)) return false;
  rmSync(socketPath, { force: true });
  return tryListen(server, socketPath);
}

function tryListen(server: Server, socketPath: string): Promise<boolean> {
  return new Promise((resolve, reject) => {
    const onError = (error: NodeJS.ErrnoException) => {
      server.off("listening", onListening);
      if (error.code === "EADDRINUSE") resolve(false);
      else reject(error);
    };
    const onListening = () => {
      server.off("error", onError);
      resolve(true);
    };
    server.once("error", onError);
    server.once("listening", onListening);
    server.listen(socketPath);
  });
}

function isSomeoneListening(socketPath: string): Promise<boolean> {
  return new Promise((resolve) => {
    const probe = createConnection(socketPath);
    probe.once("connect", () => {
      probe.destroy();
      resolve(true);
    });
    probe.once("error", () => resolve(false));
  });
}
