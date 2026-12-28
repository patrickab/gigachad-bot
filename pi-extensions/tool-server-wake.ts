/**
 * Gives a terminal Pi session what gigachad's tool server has for it: wake lines and other agents' messages.
 * Needs `GIGACHAD_TOOLS_TOKEN` (unset: stays idle) and development's tool server (`GIGACHAD_TOOLS_PORT` overrides its port).
 * Sets `GIGACHAD_TOOLS_SESSION`, which the server's entry in `~/.pi/agent/mcp.json` reads.
 */
import { existsSync } from "node:fs";
import { setTimeout as sleep } from "node:timers/promises";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Box, Text } from "@earendil-works/pi-tui";
// Relative import: holds through the link in `~/.pi/agent/extensions/`, as Pi loads a linked file from its real location
import addresses from "../deploy/addresses.json";

export const SESSION_ENV = "GIGACHAD_TOOLS_SESSION";
const TOOLS_ADDRESS = addresses.development.tools;
const WAKE_TYPE = "gigachad-tools-wake";
const MESSAGE_TYPE = "gigachad-tools-message";
const RECONNECT_DELAY_MS = 2_000;
// Pi does not report when the session holds a message, so confirming looks for it at this interval
const CONFIRM_INTERVAL_MS = 1_000;
const HTTP_NO_CONTENT = 204;
const HTTP_UNAUTHORIZED = 401;
const HTTP_NOT_FOUND = 404;
const HTTP_GONE = 410;

type ServerSentEvent = { id?: string; event: string; data: string };

/** `text` is for the agent, `summary` one line for people. */
type AgentMessage = { id: string; text: string; summary: string };
type MessageDetails = Pick<AgentMessage, "id" | "summary">;

type SessionManager = ExtensionContext["sessionManager"];

/** `signal` aborts when the session ends or the token is refused. */
type ServerConnection = {
  sessionUrl: string;
  authorization: string;
  signal: AbortSignal;
  onTokenRefused(): void;
};

export default function (pi: ExtensionAPI) {
  let connection: AbortController | undefined;
  let inbox: Inbox | undefined;

  function disconnect(): void {
    connection?.abort();
    connection = undefined;
    inbox = undefined;
  }

  pi.on("session_start", (_event, ctx) => {
    const session = ctx.sessionManager.getSessionId();
    // Set before anything async: `builtin:mcp` runs after user extensions and reads it one `setImmediate` later
    process.env[SESSION_ENV] = session;
    disconnect();
    const token = process.env.GIGACHAD_TOOLS_TOKEN;
    if (!token) return;

    const controller = new AbortController();
    const port = process.env.GIGACHAD_TOOLS_PORT || TOOLS_ADDRESS.port;
    const server: ServerConnection = {
      sessionUrl: `http://${TOOLS_ADDRESS.host}:${port}/sessions/${encodeURIComponent(session)}`,
      authorization: `Bearer ${token}`,
      signal: controller.signal,
      onTokenRefused() {
        if (controller.signal.aborted) return;
        controller.abort();
        ctx.ui.notify("gigachad tool server refused GIGACHAD_TOOLS_TOKEN: its wake-ups and messages stay off", "error");
      },
    };
    const sessionInbox = createInbox(pi, ctx, server);
    connection = controller;
    inbox = sessionInbox;

    void followEvents(server, (event) => {
      if (event.event === "wake") wake(pi, JSON.parse(event.data) as { line: string });
      else if (event.event === "message") sessionInbox.receive(JSON.parse(event.data) as AgentMessage);
    });
  });

  pi.on("agent_settled", (event) => inbox?.giveDroppedAgain({ wasInterrupted: event.aborted }));

  // `/compact` interrupts a run but keeps Pi's queue, so a message given again can still arrive from there
  pi.on("message_end", ({ message }, ctx) => {
    if (message.role !== "custom" || message.customType !== MESSAGE_TYPE) return;
    const { id } = message.details as MessageDetails;
    if (!holdsMessage(ctx.sessionManager, id)) return;
    const note = `Message ${id} is already in this conversation.`;
    return { message: { ...message, content: note, details: { id, summary: note } } };
  });

  pi.registerMessageRenderer<MessageDetails>(MESSAGE_TYPE, (message, { expanded, keyHint }, theme) => {
    if (expanded || message.details === undefined) return undefined; // Pi shows the whole text
    const box = new Box(1, 1, (text) => theme.bg("customMessageBg", text));
    box.addChild(new Text(`${message.details.summary}\n${keyHint("app.tools.expand", "to read all")}`, 0, 0));
    return box;
  });

  pi.on("session_shutdown", disconnect);
}

function wake(pi: ExtensionAPI, { line }: { line: string }): void {
  pi.sendMessage({ customType: WAKE_TYPE, content: line, display: true }, { triggerTurn: true, deliverAs: "followUp" });
}

interface Inbox {
  /** Gives `message` to the agent once and confirms it to the server when the session holds it. */
  receive(message: AgentMessage): void;
  /** For a settled run: gives again what left Pi's queue unread, after an interrupt without starting a turn. */
  giveDroppedAgain(options: { wasInterrupted: boolean }): void;
}

function createInbox(pi: ExtensionAPI, ctx: ExtensionContext, server: ServerConnection): Inbox {
  const unconfirmed = new Set<string>();
  // Given to a running agent. Pi does not report that an interrupt cleared its queue, so these are checked on settling
  const queued = new Map<string, AgentMessage>();

  function give({ id, text, summary }: AgentMessage, options: { triggerTurn: boolean }): void {
    const details: MessageDetails = { id, summary };
    pi.sendMessage({ customType: MESSAGE_TYPE, content: text, display: true, details }, { ...options, deliverAs: "steer" });
  }

  async function confirmOnceHeld(id: string): Promise<void> {
    while (!server.signal.aborted) {
      const isDone = isMessageStored(ctx.sessionManager, id) && (await confirmMessage(server, id));
      if (isDone) break;
      await sleepUnlessAborted(CONFIRM_INTERVAL_MS, server.signal);
    }
    unconfirmed.delete(id);
  }

  return {
    receive(message) {
      if (unconfirmed.has(message.id)) return;
      unconfirmed.add(message.id);
      if (!holdsMessage(ctx.sessionManager, message.id)) {
        if (!ctx.isIdle()) queued.set(message.id, message);
        give(message, { triggerTurn: true });
      }
      void confirmOnceHeld(message.id);
    },

    giveDroppedAgain({ wasInterrupted }) {
      const messages = [...queued.values()];
      queued.clear();
      for (const message of messages) {
        if (!holdsMessage(ctx.sessionManager, message.id)) give(message, { triggerTurn: !wasInterrupted });
      }
    },
  };
}

function holdsMessage(sessionManager: SessionManager, id: string): boolean {
  return sessionManager
    .getEntries()
    .some(
      (entry) =>
        entry.type === "custom_message" &&
        entry.customType === MESSAGE_TYPE &&
        (entry.details as MessageDetails).id === id,
    );
}

/** Whether the message survives a crash: Pi writes a new session's file only with its first user or assistant message. */
function isMessageStored(sessionManager: SessionManager, id: string): boolean {
  const file = sessionManager.getSessionFile();
  const isSessionWritten = file === undefined || existsSync(file);
  return isSessionWritten && holdsMessage(sessionManager, id);
}

/** True when confirming is over: recorded, or nothing left to record. */
async function confirmMessage(server: ServerConnection, id: string): Promise<boolean> {
  try {
    const { status } = await fetch(`${server.sessionUrl}/messages/${encodeURIComponent(id)}/confirm`, {
      method: "POST",
      headers: { Authorization: server.authorization },
      signal: server.signal,
    });
    if (status === HTTP_UNAUTHORIZED) server.onTokenRefused();
    return status === HTTP_NO_CONTENT || status === HTTP_NOT_FOUND;
  } catch {
    return false; // No connection: the caller repeats, unless the session ended.
  }
}

/** Follows the session's events until the connection's signal aborts, reconnecting after every drop. */
async function followEvents(server: ServerConnection, onEvent: (event: ServerSentEvent) => void): Promise<void> {
  const { signal } = server;
  let cursor: string | undefined;
  while (!signal.aborted) {
    const headers: Record<string, string> = { Authorization: server.authorization, Accept: "text/event-stream" };
    if (cursor !== undefined) headers["Last-Event-ID"] = cursor;
    try {
      const response = await fetch(`${server.sessionUrl}/events`, { headers, signal });
      if (response.status === HTTP_GONE) {
        // The server no longer has the cursor, e.g. genai-host restarted
        cursor = undefined;
        continue;
      }
      if (response.status === HTTP_UNAUTHORIZED) {
        server.onTokenRefused();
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
    await sleepUnlessAborted(RECONNECT_DELAY_MS, signal);
  }
}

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

function sleepUnlessAborted(milliseconds: number, signal: AbortSignal): Promise<void> {
  return sleep(milliseconds, undefined, { signal }).catch(() => undefined);
}
