/**
 * Wakes terminal Pi for gigachad's MCP tool server: the server's wake lines start a turn, its UI-only parts show in
 * the transcript for the user only.
 *
 * - Consumes the kit's `GET /sessions/<sessionId>/events` (harness-bridge contract `tool-server`) of
 *   development's tool server in `deploy/addresses.json` (`GIGACHAD_TOOLS_PORT` overrides the port) with the fixed
 *   token `GIGACHAD_TOOLS_TOKEN`; unset: the extension stays idle
 * - Pi loads a linked extension from its real location, so the relative import of the addresses holds through the link
 * - Provides `GIGACHAD_TOOLS_SESSION` in Pi's own environment: the `Harness-Bridge-Session` header of the `gigachad`
 *   entry in `~/.pi/agent/mcp.json` reads it, so the server knows which session calls (README.md)
 *   - Set first thing in `session_start`: user extensions run before `builtin:mcp`, whose connections resolve their
 *     headers only after a `setImmediate`, and reconnect per session
 * - A wake line becomes one follow-up message that triggers a turn; a UI-only part one custom entry, never model context
 * - A dropped stream resumes from its last event id after `RECONNECT_DELAY_MS`; 410 (the cursor is gone, e.g. genai-host
 *   restarted) reconnects without one; 401 stops with a notice (wrong token); `session_shutdown` ends the stream
 */
import { setTimeout as sleep } from "node:timers/promises";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Text } from "@earendil-works/pi-tui";
import addresses from "../deploy/addresses.json";

export const SESSION_ENV = "GIGACHAD_TOOLS_SESSION";
const TOOLS_ADDRESS = addresses.development.tools;
const WAKE_TYPE = "gigachad-tools-wake";
const UI_ONLY_TYPE = "gigachad-tools-ui-only";
const RECONNECT_DELAY_MS = 2_000;
const COLLAPSED_LINES = 5;
const HTTP_GONE = 410;
const HTTP_UNAUTHORIZED = 401;

type ServerSentEvent = { id?: string; event: string; data: string };
/** The fields of the kit's `UiOnlyPart` this extension shows. */
type UiOnlyPart = { tool: string; content: unknown };

export default function (pi: ExtensionAPI) {
  let stream: AbortController | undefined;

  function handle(event: ServerSentEvent): void {
    if (event.event === "wake") {
      const { line } = JSON.parse(event.data) as { line: string };
      pi.sendMessage({ customType: WAKE_TYPE, content: line, display: true }, { triggerTurn: true, deliverAs: "followUp" });
    } else if (event.event === "ui-only") {
      pi.appendEntry<UiOnlyPart>(UI_ONLY_TYPE, JSON.parse(event.data) as UiOnlyPart);
    }
  }

  pi.registerEntryRenderer<UiOnlyPart>(UI_ONLY_TYPE, (entry, { expanded }, theme) => {
    if (entry.data === undefined) return undefined;
    const lines = describeContent(entry.data.content).split("\n");
    const shown = expanded ? lines : lines.slice(-COLLAPSED_LINES);
    return new Text(`${theme.fg("muted", `${entry.data.tool} (not in context):`)}\n${shown.join("\n")}`, 0, 0);
  });

  pi.on("session_start", (_event, ctx) => {
    const session = ctx.sessionManager.getSessionId();
    process.env[SESSION_ENV] = session;
    stream?.abort();
    stream = undefined;
    const token = process.env.GIGACHAD_TOOLS_TOKEN;
    if (!token) return;
    stream = new AbortController();
    const port = process.env.GIGACHAD_TOOLS_PORT || TOOLS_ADDRESS.port;
    const url = `http://${TOOLS_ADDRESS.host}:${port}/sessions/${encodeURIComponent(session)}/events`;
    void followEvents(url, token, stream.signal, handle, ctx);
  });

  pi.on("session_shutdown", () => {
    stream?.abort();
    stream = undefined;
  });
}

/** Reads the event stream at `url` until `signal` aborts, reconnecting after every drop. */
async function followEvents(
  url: string,
  token: string,
  signal: AbortSignal,
  onEvent: (event: ServerSentEvent) => void,
  ctx: ExtensionContext,
): Promise<void> {
  let cursor: string | undefined;
  while (!signal.aborted) {
    const headers: Record<string, string> = { Authorization: `Bearer ${token}`, Accept: "text/event-stream" };
    if (cursor !== undefined) headers["Last-Event-ID"] = cursor;
    try {
      const response = await fetch(url, { headers, signal });
      if (response.status === HTTP_GONE) {
        cursor = undefined;
        continue;
      }
      if (response.status === HTTP_UNAUTHORIZED) {
        ctx.ui.notify("gigachad tool server refused GIGACHAD_TOOLS_TOKEN: its wake-ups stay off", "error");
        return;
      }
      if (response.ok && response.body) {
        for await (const event of readServerSentEvents(response.body)) {
          cursor = event.id ?? cursor;
          onEvent(event);
        }
      }
    } catch {
      // A refused connection (genai-host restarting) or a dropped stream: try again below, unless shutting down.
    }
    await delay(RECONNECT_DELAY_MS, signal);
  }
}

/** Parses a `text/event-stream` body; comments and events without data are skipped. */
async function* readServerSentEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<ServerSentEvent> {
  const decoder = new TextDecoder();
  let buffered = "";
  for await (const chunk of body) {
    buffered += decoder.decode(chunk, { stream: true }).replaceAll("\r\n", "\n");
    let boundary = buffered.indexOf("\n\n");
    while (boundary !== -1) {
      const event = parseEvent(buffered.slice(0, boundary));
      buffered = buffered.slice(boundary + 2);
      if (event !== undefined) yield event;
      boundary = buffered.indexOf("\n\n");
    }
  }
}

function parseEvent(block: string): ServerSentEvent | undefined {
  const event: ServerSentEvent = { event: "message", data: "" };
  const dataLines: string[] = [];
  for (const line of block.split("\n")) {
    const colon = line.indexOf(":");
    if (colon === 0) continue;
    const field = colon === -1 ? line : line.slice(0, colon);
    const value = colon === -1 ? "" : line.slice(colon + 1).replace(/^ /, "");
    if (field === "id") event.id = value;
    else if (field === "event") event.event = value;
    else if (field === "data") dataLines.push(value);
  }
  if (dataLines.length === 0) return undefined;
  event.data = dataLines.join("\n");
  return event;
}

function describeContent(content: unknown): string {
  return typeof content === "string" ? content : JSON.stringify(content, null, 2);
}

/** Waits `milliseconds`, or less when `signal` aborts. */
function delay(milliseconds: number, signal: AbortSignal): Promise<void> {
  return sleep(milliseconds, undefined, { signal }).catch(() => undefined);
}
