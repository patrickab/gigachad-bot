// The t3 adapter's client for the fork's wire: one authenticated WebSocket speaking Effect RPC with
// JSON serialization, plus bearer-authenticated HTTP. Internal to `src/t3/`; no package entry exports it.
// - Frames follow effect 4.2.0 `RpcMessage` encoded shapes; payloads and results stay in their
//   Schema-encoded JSON form, typed by the caller (the generic result types are unchecked)
// - Stream chunks are acknowledged once the consumer has taken every value of the chunk: the server
//   sends the next chunk only after that Ack, so a slow consumer applies backpressure
// - Every failure is a `WireError`; a dropped connection rejects every pending call and stream
// - `isClosed` tells a failure caused by the client's own `close()` from a lost connection (same error kind)

const WEBSOCKET_TICKET_PATH = "/api/auth/websocket-ticket";
const ORCHESTRATION_PROTOCOL = 2;
const HTTP_UNAUTHORIZED = 401;

/**
 * Why a wire operation failed.
 * - `unauthorized`: the server refused the token (401)
 * - `unavailable`: server not reachable, or the connection was lost or closed
 * - `rpc_failed`: the server answered the RPC with a failure; `serverError` holds it as encoded
 */
export type WireErrorKind = "unauthorized" | "unavailable" | "rpc_failed";

export class WireError extends Error {
  readonly kind: WireErrorKind;
  /** `rpc_failed` only: the `error` of the server's `Fail` cause, else the whole encoded cause or defect. */
  readonly serverError: unknown;

  constructor(kind: WireErrorKind, message: string, serverError?: unknown) {
    super(message);
    this.name = "WireError";
    this.kind = kind;
    this.serverError = serverError;
  }
}

export interface Wire {
  /** Runs a unary RPC and resolves with its encoded success value. */
  call<Result = unknown>(tag: string, payload: unknown): Promise<Result>;
  /** Runs a streaming RPC per iteration; ending the iteration early interrupts it on the server. */
  stream<Value = unknown>(tag: string, payload: unknown): AsyncIterable<Value>;
  /** Sends `path` (absolute, e.g. `/api/...`) with the bearer token; 401 rejects as `unauthorized`. */
  http(path: string, init?: RequestInit): Promise<Response>;
  /** Closes the connection; pending calls reject as `unavailable`. Idempotent. */
  close(): void;
  /** Whether `close()` was called: tells a failure caused by the client's own close from a lost connection. */
  readonly isClosed: boolean;
}

type EncodedCause = ReadonlyArray<
  { _tag: "Fail"; error: unknown } | { _tag: "Die"; defect: unknown } | { _tag: "Interrupt" }
>;
type EncodedExit = { _tag: "Success"; value: unknown } | { _tag: "Failure"; cause: EncodedCause };
type ServerFrame =
  | { _tag: "Chunk"; requestId: string; values: unknown[] }
  | { _tag: "Exit"; requestId: string; exit: EncodedExit }
  | { _tag: "Defect"; defect: unknown }
  | { _tag: "Pong" };

/** Receives the server's frames for one request id. */
interface RequestHandler {
  onChunk(values: unknown[]): void;
  onExit(exit: EncodedExit): void;
  onError(error: WireError): void;
}

/** Opens one authenticated connection to the t3 server at `url` (`http://host:port`). */
export async function openWire(options: { url: string; token: string }): Promise<Wire> {
  const http = (path: string, init?: RequestInit) => authenticatedFetch(options, path, init);
  const ticket = await mintWebSocketTicket(http);
  const socket = await connectWebSocket(options.url, ticket);
  return new WireConnection(socket, http);
}

async function authenticatedFetch(
  options: { url: string; token: string },
  path: string,
  init: RequestInit = {},
): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${options.token}`);
  let response: Response;
  try {
    response = await fetch(new URL(path, options.url), { ...init, headers });
  } catch (cause) {
    throw new WireError("unavailable", `t3 server at ${options.url} is not reachable: ${String(cause)}`);
  }
  if (response.status === HTTP_UNAUTHORIZED) {
    throw new WireError("unauthorized", `t3 server at ${options.url} refused the token`);
  }
  return response;
}

async function mintWebSocketTicket(http: Wire["http"]): Promise<string> {
  const response = await http(WEBSOCKET_TICKET_PATH, { method: "POST" });
  if (!response.ok) {
    throw new WireError("unavailable", `WebSocket ticket request answered ${response.status}`);
  }
  const { ticket } = (await response.json()) as { ticket: string };
  return ticket;
}

function connectWebSocket(url: string, ticket: string): Promise<WebSocket> {
  const socketUrl = new URL("/ws", url.replace(/^http/, "ws"));
  socketUrl.searchParams.set("orchestrationProtocol", String(ORCHESTRATION_PROTOCOL));
  socketUrl.searchParams.set("wsTicket", ticket);
  const socket = new WebSocket(socketUrl);
  return new Promise((resolve, reject) => {
    socket.addEventListener("open", () => resolve(socket), { once: true });
    socket.addEventListener(
      "close",
      (event) =>
        reject(new WireError("unavailable", `WebSocket to ${url} closed before opening (code ${event.code})`)),
      { once: true },
    );
  });
}

function failureOf(tag: string, cause: EncodedCause): WireError {
  const failure = cause.find((reason) => reason._tag === "Fail");
  const serverError = failure ? failure.error : cause;
  return new WireError("rpc_failed", `RPC ${tag} failed: ${JSON.stringify(serverError)}`, serverError);
}

class WireConnection implements Wire {
  private readonly handlers = new Map<string, RequestHandler>();
  private nextRequestId = 0;
  private closedError: WireError | undefined;
  private isClosedByClient = false;

  constructor(
    private readonly socket: WebSocket,
    readonly http: Wire["http"],
  ) {
    socket.addEventListener("message", (event) => this.receive(String(event.data)));
    socket.addEventListener("close", (event) =>
      this.markClosed(new WireError("unavailable", `t3 connection lost (code ${event.code})`)),
    );
  }

  call<Result = unknown>(tag: string, payload: unknown): Promise<Result> {
    return new Promise((resolve, reject) => {
      const requestId = this.request(tag, payload, {
        onChunk: () => {},
        onExit: (exit) => {
          this.handlers.delete(requestId);
          if (exit._tag === "Success") resolve(exit.value as Result);
          else reject(failureOf(tag, exit.cause));
        },
        onError: reject,
      });
    });
  }

  stream<Value = unknown>(tag: string, payload: unknown): AsyncIterable<Value> {
    return { [Symbol.asyncIterator]: () => this.openStream<Value>(tag, payload) };
  }

  get isClosed(): boolean {
    return this.isClosedByClient;
  }

  close(): void {
    this.isClosedByClient = true;
    this.markClosed(new WireError("unavailable", "t3 connection closed"));
    this.socket.close();
  }

  private openStream<Value>(tag: string, payload: unknown): AsyncIterator<Value> {
    const buffered: Value[] = [];
    let ending: { error?: WireError } | undefined;
    let isAckOwed = false;
    let wakeConsumer: (() => void) | undefined;
    const wake = () => {
      wakeConsumer?.();
      wakeConsumer = undefined;
    };

    const requestId = this.request(tag, payload, {
      onChunk: (values) => {
        buffered.push(...(values as Value[]));
        isAckOwed = true;
        wake();
      },
      onExit: (exit) => {
        this.handlers.delete(requestId);
        ending = exit._tag === "Success" ? {} : { error: failureOf(tag, exit.cause) };
        wake();
      },
      onError: (error) => {
        ending = { error };
        wake();
      },
    });

    const next = async (): Promise<IteratorResult<Value>> => {
      while (true) {
        if (buffered.length > 0) return { done: false, value: buffered.shift() as Value };
        if (ending?.error) throw ending.error;
        if (ending) return { done: true, value: undefined };
        if (isAckOwed) {
          isAckOwed = false;
          this.send({ _tag: "Ack", requestId });
        }
        await new Promise<void>((resolve) => (wakeConsumer = resolve));
      }
    };
    const stop = async (): Promise<IteratorResult<Value>> => {
      const isServerStreamRunning = ending === undefined && this.handlers.delete(requestId);
      if (isServerStreamRunning && this.closedError === undefined) {
        this.send({ _tag: "Interrupt", requestId });
      }
      ending ??= {};
      buffered.length = 0;
      return { done: true, value: undefined };
    };
    return { next, return: stop };
  }

  /** Sends a Request frame and registers `handler` for its responses; returns the request id. */
  private request(tag: string, payload: unknown, handler: RequestHandler): string {
    const requestId = String(this.nextRequestId++);
    if (this.closedError) {
      handler.onError(this.closedError);
      return requestId;
    }
    this.handlers.set(requestId, handler);
    this.send({ _tag: "Request", id: requestId, tag, payload, headers: [] });
    return requestId;
  }

  private send(frame: object): void {
    this.socket.send(JSON.stringify(frame));
  }

  private receive(data: string): void {
    let frame: ServerFrame;
    try {
      frame = JSON.parse(data) as ServerFrame;
    } catch {
      this.markClosed(new WireError("rpc_failed", "t3 server sent a frame that is not JSON"));
      return;
    }
    switch (frame._tag) {
      case "Chunk":
        this.handlers.get(String(frame.requestId))?.onChunk(frame.values);
        return;
      case "Exit":
        this.handlers.get(String(frame.requestId))?.onExit(frame.exit);
        return;
      case "Defect":
        this.rejectPending(
          new WireError("rpc_failed", `t3 server defect: ${JSON.stringify(frame.defect)}`, frame.defect),
        );
        return;
      case "Pong":
        return;
    }
  }

  private markClosed(error: WireError): void {
    this.closedError ??= error;
    this.rejectPending(error);
  }

  private rejectPending(error: WireError): void {
    const handlers = [...this.handlers.values()];
    this.handlers.clear();
    for (const handler of handlers) handler.onError(error);
  }
}
