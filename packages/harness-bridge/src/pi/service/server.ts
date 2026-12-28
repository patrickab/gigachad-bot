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
// - Each call runs under its caller's trace and gives one performance record, except the methods that only wait for a
//   turn (`TURN_WAITING_METHODS`). It names the method alone, never its input
// - Closing a connection ends its event subscriptions; the service keeps running until `service.stop`,
//   a successful `service.replace` or SIGTERM
// Works with `../wire/` (frames, core methods, paths, the method types) and `eventLog.ts`; started by `main.ts`.
import { createHash } from "node:crypto";
import { chmodSync, mkdirSync, realpathSync, rmSync } from "node:fs";
import { createConnection, createServer, type Server, type Socket } from "node:net";

import { EngineError, type Cursor, type LiveEvent, type SessionId } from "harness-bridge";
import { record, runWithTrace, type Outcome } from "perf";

import { BTW_METHODS, RUN_USAGE_METHODS, STEP_HOOK_METHODS, TOOL_HOOK_METHODS, TURN_CONTROL_METHODS } from "../wire/operations";
import { defaultSessionsDir, servicePaths, type ServicePaths } from "../wire/paths";
import {
  CORE_METHODS,
  decodeFrameOrNull,
  encodeEngineError,
  encodeFrame,
  LineSplitter,
  type ClientFrame,
  type ServiceFrame,
  type ServiceMethod,
} from "../wire/protocol";
import type { ServiceSettings } from "../wire/serviceLaunch";
import { EventLog, type LoggedEvent } from "./eventLog";
import { SessionWriterLocks, type SessionOnDisk, type WriterTarget } from "./writerLock";

export type MethodHandler<Input, Output> = (input: Input) => Output | Promise<Output>;

/** What session code gets inside the service. */
export type ServiceApi = ServiceSettings & {
  /** Makes `method` callable by clients; one registered twice throws. */
  registerMethod<Input, Output>(
    method: ServiceMethod<Input, Output>,
    handler: MethodHandler<NoInfer<Input>, NoInfer<Output>>,
  ): void;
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
  /**
   * Rejects `conflict` / `open_elsewhere` while a Pi outside the service holds the session, without waiting for the
   * writer lock. While a turn may run, `session` needs its `hasOutsideWrite`.
   */
  refuseWhenHeldOutside(session: SessionOnDisk): Promise<void>;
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
/** Methods that last as long as a turn does, or until something happens in it: their time says nothing. */
const TURN_WAITING_METHODS: ReadonlySet<string> = new Set([
  TURN_CONTROL_METHODS.awaitTurn,
  RUN_USAGE_METHODS.next,
  TOOL_HOOK_METHODS.nextCall,
  STEP_HOOK_METHODS.nextStep,
]);
/** Methods that answer what a model says: recorded as model time. */
const MODEL_METHODS: ReadonlySet<string> = new Set([BTW_METHODS.btw]);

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
  private readonly methods = new Map<string, MethodHandler<never, unknown>>();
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
      registerMethod: (method, handler) => this.registerMethod(method, handler),
      appendEvent: (event) => this.eventLog.append(event),
      currentCursor: (session) => this.eventLog.currentCursor({ session }),
      publishLive: (session, event) => this.eventLog.publish(session, event),
      clearLive: (session) => this.eventLog.clearLive(session),
      withSessionWriter: (session, write) => this.writerLocks.withWriter(session, write),
      refuseWhenHeldOutside: (session) => this.writerLocks.refuseWhenHeldOutside(session),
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
    this.registerMethod(CORE_METHODS.hello, () => {
      if (this.stopping !== null) throw new EngineError("unavailable", "The Pi service is stopping");
      return {
        protocolVersion: this.protocolVersion,
        pid: process.pid,
        agentDir: settings.agentDir,
        sessionsDir: settings.sessionsDir ?? defaultSessionsDir(settings.agentDir),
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

  private registerMethod<Input, Output>(
    method: ServiceMethod<Input, Output>,
    handler: MethodHandler<NoInfer<Input>, NoInfer<Output>>,
  ): void {
    if (this.methods.has(method)) throw new Error(`The Pi service method ${method} is registered twice`);
    this.methods.set(method, handler);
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
    if (frame.kind === "call") return runWithTrace(frame.trace, () => this.call(socket, frame));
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
    const startedAt = performance.now();
    const handler = this.methods.get(frame.method);
    let outcome: Outcome = "ok";
    try {
      if (handler === undefined) throw new EngineError("unavailable", `The Pi service has no method ${frame.method}`);
      const output = await handler(frame.input as never);
      send(socket, { kind: "result", id: frame.id, output });
    } catch (error) {
      const engineError = asEngineError(error, frame.method);
      outcome = engineError.code === "unavailable" ? "error" : "refused";
      send(socket, { kind: "failure", id: frame.id, error: encodeEngineError(engineError) });
    }
    const isRecorded = handler !== undefined && !TURN_WAITING_METHODS.has(frame.method);
    if (!isRecorded) return;
    const area = MODEL_METHODS.has(frame.method) ? "model.call" : "pi.call";
    const isCallerGone = socket.destroyed;
    record({ area, name: frame.method, ms: performance.now() - startedAt, outcome: isCallerGone ? "cancelled" : outcome });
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
