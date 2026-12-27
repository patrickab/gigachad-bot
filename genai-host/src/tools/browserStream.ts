/**
 * Browser stream route `WS /browser/stream?session=<SessionId>` (contract session-browser, "genai-host stream route").
 *
 * - Consumes: a `BrowserSessions` (contract shape; the production one is `browserSessions.ts`'s), agent-browser's
 *   stream server at `ws://127.0.0.1:<stream port>/?pacing=ack`
 * - Provides: `createBrowserStream`, whose `upgrade` and `websocket` `server.ts` serves behind the full token
 *
 * Upstream messages reach the client unchanged; the client's `ack` and `config` go upstream unchanged, its `input_*`
 * only while this socket holds control; `gigachad.control` takes or releases control here and every control change of
 * the session is answered with `gigachad.status`. `gigachad.viewport` `{width, height}` resizes the page to the
 * client's panel (sizes outside `VIEWPORT_LIMITS` are ignored). Closing the socket releases the control it held.
 * An open socket counts as a viewer, which keeps the browser from idle release while the machine has room.
 * Watching never starts a browser: without a running one the socket stays open and idle (`isRunning` false in
 * `gigachad.status`) until one starts, by the agent's command or by the client's `gigachad.start`.
 * Quiet pause: once the agent has not acted for `quietMs`, the client's `ack` is held back, so agent-browser sends no
 * further frame and the panel keeps the last one; the agent acting, a control change, a resize or the client's
 * `gigachad.resume` (its viewer is back, the last frame may be outdated) lets it go on. While a human holds control the
 * stream never pauses.
 * `gigachad.read_page` is answered with `gigachad.page` `{page: {url, session}}`, the shown page's address and
 * `sessionStorage`, for a copy of it in the client's own preview; `page` is null when it cannot be read.
 * Client messages sent before the upstream opened wait for it. A failed start closes the client with 1011, the
 * upstream closing later (idle shutdown, crash) with 1012.
 */
import type { Server, ServerWebSocket } from "bun";
import type { SessionId } from "harness-bridge";
import { isRecord } from "../json.ts";

export const BROWSER_STREAM_PATH = "/browser/stream";

/** Contract session-browser's `BrowserControl`. */
export type BrowserControl = { holder: "agent" | "human"; isAgentActing: boolean; lastAgentActionAt: string | null };

/** The part of contract session-browser's `BrowserSessions` the stream route uses. */
export type BrowserStreamSessions = {
  /** Starts the browser when none runs. */
  streamPort(session: SessionId): Promise<number>;
  /** undefined when no browser runs. */
  runningStreamPort(session: SessionId): Promise<number | undefined>;
  setViewport(session: SessionId, width: number, height: number): Promise<void>;
  takeControl(session: SessionId, holderId: string): void;
  releaseControl(session: SessionId, holderId: string): void;
  readPage(session: SessionId): Promise<{ url: string; session: Record<string, string> }>;
  viewerOpened(session: SessionId): void;
  viewerClosed(session: SessionId): void;
  control(session: SessionId): BrowserControl;
  controlHolder(session: SessionId): string | undefined;
  onControl(listener: (session: SessionId, control: BrowserControl) => void): () => void;
};

/** The data of one browser stream socket; its id is the control holder id it takes control with. */
export type BrowserStreamSocketData = {
  browserStream: {
    session: SessionId;
    socketId: string;
    upstream?: WebSocket;
    /** Whether the session's browser runs; null until first looked up. */
    isRunning: boolean | null;
    isConnecting: boolean;
    /** What was asked for while a connection attempt ran: another look, or a start. */
    nextAttempt?: "look" | "start";
    /** Client messages waiting for the upstream to open; input is re-checked against control when sent. */
    pending: { message: string; isInput: boolean }[];
    /** When the stream last had a reason to run, epoch ms; quiet `quietMs` after it. */
    activeAtMs: number;
    /** The ack held back while quiet: agent-browser paces its frames on acks. */
    heldAck?: string;
    unsubscribe?: () => void;
    isClosed: boolean;
  };
};

type BrowserSocket = ServerWebSocket<BrowserStreamSocketData>;
type SocketUpgrader = Pick<Server<BrowserStreamSocketData>, "upgrade">;

export type BrowserStream = {
  /** Upgrade a `/browser/stream` request; undefined once upgraded. */
  upgrade(request: Request, url: URL, server: SocketUpgrader): Response | undefined;
  websocket: {
    open(ws: BrowserSocket): void;
    message(ws: BrowserSocket, message: string | Buffer): void;
    close(ws: BrowserSocket): void;
  };
};

const CLOSE_START_FAILED = 1011;
const CLOSE_UPSTREAM_GONE = 1012;
const DEFAULT_QUIET_MS = 10_000;
/** A WebSocket close reason holds at most 123 bytes. */
const MAX_CLOSE_REASON_BYTES = 123;
/** Page viewport sizes a client may ask for, in CSS pixels. */
const VIEWPORT_LIMITS = { minWidth: 320, maxWidth: 3840, minHeight: 200, maxHeight: 4000 };

/** Cut to at most `maxBytes` UTF-8 bytes without splitting a character. */
function truncateUtf8(text: string, maxBytes: number): string {
  const bytes = Buffer.from(text, "utf8");
  if (bytes.length <= maxBytes) return text;
  return new TextDecoder("utf-8").decode(bytes.subarray(0, maxBytes)).replace(/\uFFFD+$/, "");
}

const INPUT_TYPES: ReadonlySet<string> = new Set(["input_mouse", "input_keyboard", "input_touch"]);

function isWithin(value: unknown, minimum: number, maximum: number): value is number {
  return typeof value === "number" && value >= minimum && value <= maximum;
}

export function createBrowserStream(sessions: BrowserStreamSessions, { quietMs = DEFAULT_QUIET_MS } = {}): BrowserStream {
  function isQuiet(stream: BrowserStreamSocketData["browserStream"]): boolean {
    const { holder, isAgentActing } = sessions.control(stream.session);
    return holder === "agent" && !isAgentActing && Date.now() - stream.activeAtMs > quietMs;
  }

  /** Let the stream run for another `quietMs`, sending the ack it was paused on. */
  function wake(stream: BrowserStreamSocketData["browserStream"]): void {
    stream.activeAtMs = Date.now();
    if (stream.heldAck === undefined) return;
    forwardUpstream(stream, stream.heldAck, false);
    stream.heldAck = undefined;
  }

  function sendStatus(ws: BrowserSocket): void {
    const { session, socketId, isRunning } = ws.data.browserStream;
    const { holder, isAgentActing, lastAgentActionAt } = sessions.control(session);
    const isHeldByYou = sessions.controlHolder(session) === socketId;
    ws.send(JSON.stringify({ type: "gigachad.status", holder, isHeldByYou, isAgentActing, lastAgentActionAt, isRunning }));
  }

  /** Connects to the session's browser: a running one ("look"), or one started for it ("start"). */
  async function connectUpstream(ws: BrowserSocket, attempt: "look" | "start"): Promise<void> {
    const stream = ws.data.browserStream;
    if (stream.upstream !== undefined) return;
    if (stream.isConnecting) {
      if (stream.nextAttempt !== "start") stream.nextAttempt = attempt;
      return;
    }
    stream.isConnecting = true;
    let port: number | undefined;
    try {
      port = await (attempt === "start" ? sessions.streamPort(stream.session) : sessions.runningStreamPort(stream.session));
    } catch (error) {
      closeClient(ws, CLOSE_START_FAILED, `browser did not start: ${error instanceof Error ? error.message : String(error)}`);
      return;
    }
    stream.isConnecting = false;
    if (stream.isClosed) return;
    stream.isRunning = port !== undefined;
    sendStatus(ws);
    if (port === undefined) {
      const { nextAttempt } = stream;
      stream.nextAttempt = undefined;
      if (nextAttempt !== undefined) await connectUpstream(ws, nextAttempt);
      return;
    }
    const upstream = new WebSocket(`ws://127.0.0.1:${port}/?pacing=ack`);
    stream.upstream = upstream;
    let isOpen = false;
    upstream.onopen = () => {
      isOpen = true;
      const isHeldByThisSocket = sessions.controlHolder(stream.session) === stream.socketId;
      for (const { message, isInput } of stream.pending.splice(0)) {
        if (!isInput || isHeldByThisSocket) upstream.send(message);
      }
    };
    upstream.onmessage = (event) => {
      if (!stream.isClosed) ws.send(event.data as string | Buffer);
    };
    upstream.onclose = () => {
      if (isOpen) closeClient(ws, CLOSE_UPSTREAM_GONE, "browser stream closed");
      else closeClient(ws, CLOSE_START_FAILED, `browser stream on port ${port} is unreachable`);
    };
  }

  function closeClient(ws: BrowserSocket, code: number, reason: string): void {
    if (ws.data.browserStream.isClosed) return;
    ws.close(code, truncateUtf8(reason, MAX_CLOSE_REASON_BYTES));
  }

  function resizePage(session: SessionId, width: unknown, height: unknown): void {
    const { minWidth, maxWidth, minHeight, maxHeight } = VIEWPORT_LIMITS;
    if (!isWithin(width, minWidth, maxWidth) || !isWithin(height, minHeight, maxHeight)) return;
    sessions.setViewport(session, Math.round(width), Math.round(height)).catch((error: unknown) => {
      console.error(`genai-host: browser viewport of session ${session} not set: ${error instanceof Error ? error.message : String(error)}`);
    });
  }

  async function sendPage(ws: BrowserSocket): Promise<void> {
    const { session } = ws.data.browserStream;
    const page = await sessions.readPage(session).catch((error: unknown) => {
      console.error(`genai-host: page of session ${session} not read: ${error instanceof Error ? error.message : String(error)}`);
      return null;
    });
    if (!ws.data.browserStream.isClosed) ws.send(JSON.stringify({ type: "gigachad.page", page }));
  }

  function forwardUpstream(stream: BrowserStreamSocketData["browserStream"], message: string, isInput: boolean): void {
    if (stream.upstream?.readyState === WebSocket.OPEN) stream.upstream.send(message);
    else stream.pending.push({ message, isInput });
  }

  return {
    upgrade(request, url, server) {
      const session = url.searchParams.get("session");
      if (!session) return new Response("expected ?session=<id>", { status: 400 });
      const data: BrowserStreamSocketData = {
        browserStream: { session: session as SessionId, socketId: crypto.randomUUID(), pending: [], isRunning: null, isConnecting: false, activeAtMs: Date.now(), isClosed: false },
      };
      return server.upgrade(request, { data }) ? undefined : new Response("upgrade failed", { status: 400 });
    },

    websocket: {
      open(ws) {
        const stream = ws.data.browserStream;
        sessions.viewerOpened(stream.session);
        stream.unsubscribe = sessions.onControl((session) => {
          if (session !== stream.session || stream.isClosed) return;
          wake(stream);
          sendStatus(ws);
          void connectUpstream(ws, "look");
        });
        sendStatus(ws);
        void connectUpstream(ws, "look");
      },

      message(ws, message) {
        const stream = ws.data.browserStream;
        const text = typeof message === "string" ? message : message.toString("utf8");
        let parsed: unknown;
        try {
          parsed = JSON.parse(text);
        } catch {
          return;
        }
        if (!isRecord(parsed) || typeof parsed.type !== "string") return;
        if (parsed.type === "gigachad.control") {
          if (parsed.take === true) sessions.takeControl(stream.session, stream.socketId);
          else if (parsed.take === false) sessions.releaseControl(stream.session, stream.socketId);
          return;
        }
        if (parsed.type === "gigachad.start") {
          void connectUpstream(ws, "start");
          return;
        }
        if (parsed.type === "gigachad.viewport") {
          resizePage(stream.session, parsed.width, parsed.height);
          wake(stream);
          return;
        }
        if (parsed.type === "gigachad.read_page") {
          void sendPage(ws);
          return;
        }
        if (parsed.type === "gigachad.resume") {
          wake(stream);
          return;
        }
        if (parsed.type === "ack") {
          if (isQuiet(stream)) stream.heldAck = text;
          else forwardUpstream(stream, text, false);
          return;
        }
        const isHeldByThisSocket = sessions.controlHolder(stream.session) === stream.socketId;
        const isForwarded = parsed.type === "config" || (INPUT_TYPES.has(parsed.type) && isHeldByThisSocket);
        if (isForwarded) forwardUpstream(stream, text, INPUT_TYPES.has(parsed.type));
      },

      close(ws) {
        const stream = ws.data.browserStream;
        stream.isClosed = true;
        stream.unsubscribe?.();
        sessions.releaseControl(stream.session, stream.socketId);
        sessions.viewerClosed(stream.session);
        stream.upstream?.close();
      },
    },
  };
}
