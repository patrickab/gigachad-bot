// The `intercom` tool of gigachad's MCP tool server (contract gigachad-tool-server): sessions of any harness message
// each other, after the Pi package `pi-intercom` (core actions only: list, send, ask, reply, read).
// - Recipients learn of a message through one wake line (`deps.wake`, at most 500 characters); a message that does
//   not fit is named there by its id and read through `read`. Every message stays readable until evicted
// - No action waits for another session: `ask` returns once delivered, and the `reply` wakes the asker as a message
// - An ask stays open until its reply reached the asker or the ask was evicted, so a failed reply can be sent again
// - Reply hints name the ask's id: a late reply is then refused instead of reaching another session that asks
// - State is this process's memory only (no broker): a genai-host restart drops messages and open asks
// - `list` shows a bounded part of the sessions; `to` still reaches every one of them
// - Sessions are the engine's (`deps.listSessions`) plus every session that called the tool (a terminal Pi's)
import type { Json, SessionId } from "harness-bridge";
import type { Tool, ToolContext, ToolResult } from "harness-bridge/tools";
import type { KnownSession, ToolDeps, ToolFactory } from "./deps";

const MAX_WAKE_LINE_LENGTH = 500;
const MAX_HELD_MESSAGES = 256;
const MAX_SENDER_NAME_LENGTH = 60;
const MAX_LISTED_SESSIONS = 30;
const RECENT_MS = 24 * 60 * 60 * 1000;

type Message = {
  id: string;
  from: SessionId;
  to: SessionId;
  text: string;
  kind: "message" | "ask" | "reply";
  /** The ask a reply answers. */
  answers?: string;
  /** An ask nobody replied to yet. */
  isOpenAsk: boolean;
};

/** `workspace`, `status` and `updatedAt` are null for a terminal session. */
type Peer = { session: SessionId; title: string | null; workspace: string | null; status: string | null; updatedAt: string | null };

type Intercom = {
  /** Received messages, oldest first, at most `MAX_HELD_MESSAGES`. */
  messages: Message[];
  /** Sessions that called the tool, so terminal sessions the engine does not know can be listed and reached. */
  callers: Set<SessionId>;
  /** Sessions the engine ever listed: one it no longer knows was deleted, while a terminal session was never known. */
  engineSessions: Set<SessionId>;
};

const INPUT_SCHEMA = {
  type: "object",
  properties: {
    action: { type: "string", enum: ["list", "send", "ask", "reply", "read"] },
    to: { type: "string", description: "send, ask: the recipient's session id, id prefix or title. reply: the asker, when several sessions asked" },
    message: { type: "string", description: "send, ask, reply: the text" },
    messageId: { type: "string", description: "read: the id of a received message. reply: the id of the ask you answer; it decides over `to`" },
    query: { type: "string", description: "list: search all sessions, older ones too, by title, folder or id" },
  },
  required: ["action"],
} satisfies { [key: string]: Json };

const DESCRIPTION = [
  "Message other agent sessions.",
  "list: running sessions and those of the last 24 hours; `query` searches all of them.",
  "send: deliver a message and return at once.",
  "ask: deliver a question and return at once; the reply wakes you as a message later, so go on or end your turn, never poll.",
  "reply: answer an ask you received (`messageId` names the ask; without it `to` picks the asker when several wait).",
  "read: the full text of a received message by its id.",
].join(" ");

export const intercomTools: ToolFactory = (deps) => {
  const intercom: Intercom = { messages: [], callers: new Set(), engineSessions: new Set() };
  const tool: Tool = {
    name: "intercom",
    description: DESCRIPTION,
    inputSchema: INPUT_SCHEMA,
    call: async (input, context) => {
      intercom.callers.add(context.session);
      try {
        return await runAction(deps, intercom, input, context);
      } catch (error) {
        return { text: error instanceof Error ? error.message : String(error), isError: true };
      }
    },
  };
  return [tool];
};

async function runAction(deps: ToolDeps, intercom: Intercom, input: { [key: string]: Json }, context: ToolContext): Promise<ToolResult> {
  switch (input.action) {
    case "list":
      return { text: list(await listPeers(deps, intercom), optionalString(input, "query"), context.session) };
    case "send":
      return send(deps, intercom, input, context);
    case "ask":
      return ask(deps, intercom, input, context);
    case "reply":
      return reply(deps, intercom, input, context);
    case "read":
      return { text: read(intercom, input, context) };
    default:
      throw new Error(`Unknown action ${JSON.stringify(input.action)}; expected list, send, ask, reply or read`);
  }
}

async function send(deps: ToolDeps, intercom: Intercom, input: { [key: string]: Json }, context: ToolContext): Promise<ToolResult> {
  const message = await sendToPeer(deps, intercom, input, context, "message");
  return { text: `Message ${message.id} sent to ${message.to}` };
}

async function ask(deps: ToolDeps, intercom: Intercom, input: { [key: string]: Json }, context: ToolContext): Promise<ToolResult> {
  const message = await sendToPeer(deps, intercom, input, context, "ask");
  return { text: `Ask ${message.id} delivered to ${message.to}. The reply wakes you as a message; do not wait or poll for it` };
}

async function reply(deps: ToolDeps, intercom: Intercom, input: { [key: string]: Json }, context: ToolContext): Promise<ToolResult> {
  const text = requiredString(input, "message");
  const asked = askToAnswer(intercom, context.session, optionalString(input, "messageId"), optionalString(input, "to"));
  // Closed while its reply is under way, so a second reply cannot answer it too
  asked.isOpenAsk = false;
  try {
    const peers = await listPeers(deps, intercom);
    await deliver(deps, intercom, peers, { from: context.session, to: asked.from, text, kind: "reply", answers: asked.id });
  } catch (error) {
    asked.isOpenAsk = true;
    throw error;
  }
  return { text: `Reply to ask ${asked.id} delivered to ${asked.from}` };
}

function read(intercom: Intercom, input: { [key: string]: Json }, context: ToolContext): string {
  const messageId = requiredString(input, "messageId");
  const message = intercom.messages.find((held) => held.id === messageId && held.to === context.session);
  if (message === undefined) throw new Error(`No received message ${messageId} is held for this session`);
  const replyHint = message.isOpenAsk ? `\n\nTo answer, use ${replyCall(message)}` : "";
  return `From ${message.from}:\n\n${message.text}${replyHint}`;
}

/** Delivers the call's `message` to the session its `to` names. */
async function sendToPeer(
  deps: ToolDeps,
  intercom: Intercom,
  input: { [key: string]: Json },
  context: ToolContext,
  kind: "message" | "ask",
): Promise<Message> {
  const text = requiredString(input, "message");
  const peers = await listPeers(deps, intercom);
  const recipient = resolveRecipient(peers, requiredString(input, "to"));
  if (recipient.session === context.session) throw new Error("A session cannot message itself");
  return deliver(deps, intercom, peers, { from: context.session, to: recipient.session, text, kind });
}

/** Rejects for a deleted recipient, whose wake would not fail. Holds the message for its recipient, then wakes the recipient; a message whose wake failed is not kept. */
async function deliver(deps: ToolDeps, intercom: Intercom, peers: Peer[], draft: Omit<Message, "id" | "isOpenAsk">): Promise<Message> {
  const isDeleted = intercom.engineSessions.has(draft.to) && (await deps.sessionWorkspace(draft.to)) === undefined;
  if (isDeleted) throw new Error(`Could not deliver to ${draft.to}: the session was deleted`);
  const message: Message = { ...draft, id: crypto.randomUUID().slice(0, 8), isOpenAsk: draft.kind === "ask" };
  hold(intercom, message);
  const sender = peers.find((peer) => peer.session === message.from);
  try {
    await deps.wake(message.to, wakeLine(message, sender?.title ?? null));
  } catch (error) {
    intercom.messages = intercom.messages.filter((held) => held !== message);
    throw new Error(`Could not deliver to ${message.to}: ${error instanceof Error ? error.message : String(error)}`);
  }
  return message;
}

function hold(intercom: Intercom, message: Message): void {
  intercom.messages.push(message);
  const evictedCount = intercom.messages.length - MAX_HELD_MESSAGES;
  if (evictedCount > 0) intercom.messages.splice(0, evictedCount);
}

function replyCall(ask: Message): string {
  return `intercom({action: "reply", messageId: "${ask.id}", message: "..."})`;
}

/** The whole message when it fits on one line, else a pointer to `read`; the length limit never cuts the hints. */
function wakeLine(message: Message, senderTitle: string | null): string {
  const sender = senderTitle === null ? message.from : `${senderTitle.slice(0, MAX_SENDER_NAME_LENGTH)} (${message.from})`;
  const kind = message.kind === "reply" ? `Intercom reply to your ask ${message.answers},` : `Intercom ${message.kind}`;
  const replyHint = message.kind === "ask" ? ` Answer with ${replyCall(message)}.` : "";
  const fullLine = `${kind} ${message.id} from ${sender}: ${message.text}${replyHint}`;
  const isSingleLine = !/[\r\n]/.test(message.text);
  if (isSingleLine && fullLine.length <= MAX_WAKE_LINE_LENGTH) return fullLine;
  const hints = ` Read it with intercom({action: "read", messageId: "${message.id}"}).${replyHint}`;
  const summary = `${kind} ${message.id} from ${sender} (${message.text.length} characters).`;
  return summary.slice(0, MAX_WAKE_LINE_LENGTH - hints.length) + hints;
}

function askToAnswer(intercom: Intercom, session: SessionId, messageId: string | undefined, asker: string | undefined): Message {
  const asksToMe = intercom.messages.filter((held) => held.isOpenAsk && held.to === session);
  if (messageId !== undefined) {
    const namedAsk = asksToMe.find((open) => open.id === messageId);
    if (namedAsk !== undefined) return namedAsk;
    throw new Error(
      `Ask ${messageId} does not wait for a reply from this session: it was answered or is no longer held, or the id is wrong; use send to message its sender`,
    );
  }
  const candidates = asker === undefined ? asksToMe : asksToMe.filter((open) => open.from.startsWith(asker));
  if (candidates.length === 1) return candidates[0]!;
  if (candidates.length === 0) throw new Error("No such ask waits for a reply from this session; use send to message a session");
  const asks = candidates.map((open) => `${open.id} from ${open.from}`).join(", ");
  throw new Error(`Several asks wait for a reply (${asks}); name one in messageId`);
}

async function listPeers(deps: ToolDeps, intercom: Intercom): Promise<Peer[]> {
  const engineSessions = await deps.listSessions();
  const enginePeers = engineSessions.map((known: KnownSession): Peer => ({ ...known }));
  const engineIds = new Set(enginePeers.map((peer) => peer.session));
  for (const session of engineIds) intercom.engineSessions.add(session);
  const terminalPeers = [...intercom.callers]
    .filter((session) => !engineIds.has(session))
    .map((session): Peer => ({ session, title: null, workspace: null, status: null, updatedAt: null }));
  return [...enginePeers, ...terminalPeers];
}

/** Exact id, then exact title (case-insensitive), then id prefix; each must name one session. */
function resolveRecipient(peers: Peer[], target: string): Peer {
  const byId = peers.find((peer) => peer.session === target);
  if (byId !== undefined) return byId;
  const loweredTarget = target.toLowerCase();
  const byTitle = peers.filter((peer) => peer.title?.toLowerCase() === loweredTarget);
  const matches = byTitle.length > 0 ? byTitle : peers.filter((peer) => peer.session.startsWith(target));
  if (matches.length === 1) return matches[0]!;
  if (matches.length === 0) throw new Error(`No session matches ${JSON.stringify(target)}; list shows the sessions`);
  throw new Error(`${matches.length} sessions match ${JSON.stringify(target)}; name one by its id`);
}

/** Sessions matching `query`, or without one the active and recent ones: running first, at most `MAX_LISTED_SESSIONS`. */
function list(peers: Peer[], query: string | undefined, self: SessionId): string {
  const matches = peers.filter((peer) => (query === undefined ? isActiveOrRecent(peer) : matchesQuery(peer, query)));
  const running = matches.filter((peer) => peer.status === "running");
  const others = matches.filter((peer) => peer.status !== "running");
  const listed = [...running, ...others].slice(0, MAX_LISTED_SESSIONS);
  const lines = listed.map((peer) => formatPeer(peer, peer.session === self));
  if (query !== undefined) {
    if (matches.length === 0) return `No session matches ${JSON.stringify(query)}`;
    const hiddenCount = matches.length - listed.length;
    return [...lines, ...(hiddenCount > 0 ? [`${hiddenCount} more match; narrow the query`] : [])].join("\n");
  }
  if (listed.length === 0) lines.push("No active or recent sessions");
  const hiddenCount = peers.length - listed.length;
  return [...lines, ...(hiddenCount > 0 ? [`${hiddenCount} more not shown; find them with query`] : [])].join("\n");
}

/** A terminal session has no time; it called the tool since this process started. */
function isActiveOrRecent(peer: Peer): boolean {
  return peer.status === "running" || peer.updatedAt === null || Date.now() - Date.parse(peer.updatedAt) < RECENT_MS;
}

function matchesQuery(peer: Peer, query: string): boolean {
  const loweredQuery = query.toLowerCase();
  return [peer.title, peer.workspace, peer.session].some((text) => text?.toLowerCase().includes(loweredQuery));
}

function formatPeer(peer: Peer, isSelf: boolean): string {
  const name = peer.title === null ? peer.session : `${peer.title} (${peer.session})`;
  const workspace = peer.workspace === null ? "terminal session" : peer.workspace;
  const tags = [peer.status, isSelf ? "self" : null].filter((tag) => tag !== null);
  const tagText = tags.length > 0 ? ` [${tags.join(", ")}]` : "";
  return `• ${name} — ${workspace}${tagText}`;
}

function requiredString(input: { [key: string]: Json }, key: string): string {
  const value = input[key];
  if (typeof value !== "string" || value.length === 0) throw new Error(`${key} must be a non-empty string`);
  return value;
}

function optionalString(input: { [key: string]: Json }, key: string): string | undefined {
  const value = input[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "string") throw new Error(`${key} must be a string`);
  return value;
}
