/**
 * WebSocket route that shows a client the live picture of a session's browser and lets it take control. Watching starts
 * no browser: the socket waits until one starts. The picture pauses while the agent is quiet and no human holds control.
 */
import type { Server, ServerWebSocket } from "bun";
import type { SessionId } from "harness-bridge";
import { isRecord } from "../json.ts";
import type { AgentBrowser } from "./browserSessions.ts";

export const BROWSER_STREAM_PATH = "/browser/stream";

export type BrowserStreamSessions = Pick<
  AgentBrowser,
  | "streamPort"
  | "runningStreamPort"
  | "setViewport"
  | "takeControl"
  | "releaseControl"
  | "readPage"
  | "viewerOpened"
  | "viewerClosed"
  | "control"
  | "controlHolder"
  | "onControl"
>;

export type BrowserStreamSocketData = {
  browserStream: {
    session: SessionId;
    /** Also the holder id this socket takes control with. */
    socketId: string;
    upstream?: WebSocket;
    /** Whether the session's browser runs; null until first looked up. */
    isRunning: boolean | null;
    isConnecting: boolean;
    /** What was asked for while a connection attempt ran: another look, or a start. */
    nextAttempt?: "look" | "start";
    /** Client messages waiting for the upstream to open. */
    pending: { message: string; isInput: boolean }[];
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
  /** Undefined once upgraded, else the refusal. */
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
/** In CSS pixels. */
const VIEWPORT_LIMITS = { minWidth: 320, maxWidth: 3840, minHeight: 200, maxHeight: 4000 };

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
