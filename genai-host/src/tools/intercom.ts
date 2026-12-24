// The `intercom` tool of gigachad's MCP tool server (contract gigachad-tool-server): sessions of any harness message
// each other, after the Pi package `pi-intercom` (core actions only: list, send, ask, reply, read).
// - Recipients learn of a message through one wake line (`deps.wake`, at most 500 characters); a message that does
//   not fit is named there by its id and read through `read`. Every message stays readable until evicted
// - `ask` blocks its call until the recipient's `reply`, its timeout or the caller's abort; the reply is its result
// - State is this process's memory only (no broker): a genai-host restart drops messages and open asks
// - Sessions are the engine's (`deps.listSessions`) plus every session that called the tool (a terminal Pi's)
import type { Json, SessionId } from "harness-bridge";
import type { Tool, ToolContext, ToolResult } from "harness-bridge/tools";
import type { KnownSession, ToolDeps, ToolFactory } from "./deps";

const MAX_WAKE_LINE_LENGTH = 500;
const MAX_HELD_MESSAGES = 256;
const DEFAULT_ASK_TIMEOUT_SECONDS = 600;
const MAX_ASK_TIMEOUT_SECONDS = 3600;
const MAX_SENDER_NAME_LENGTH = 60;

type Message = {
  id: string;
  from: SessionId;
  to: SessionId;
  text: string;
  isAsk: boolean;
};

type OpenAsk = { message: Message; answer(reply: string): void };

type Peer = { session: SessionId; title: string | null; workspace: string | null; status: string | null };

type Intercom = {
  /** Received messages, oldest first, at most `MAX_HELD_MESSAGES`. */
  messages: Message[];
  /** Asks whose sender still waits, by message id. */
  openAsks: Map<string, OpenAsk>;
  /** Sessions that called the tool, so terminal sessions the engine does not know can be listed and reached. */
  callers: Set<SessionId>;
};

const INPUT_SCHEMA = {
  type: "object",
  properties: {
    action: { type: "string", enum: ["list", "send", "ask", "reply", "read"] },
    to: { type: "string", description: "send, ask: the recipient's session id, id prefix or title. reply: the asker, when several asks wait" },
    message: { type: "string", description: "send, ask, reply: the text" },
    messageId: { type: "string", description: "read: the id of a received message" },
    timeoutSeconds: { type: "number", description: `ask: how long to wait for the reply (default ${DEFAULT_ASK_TIMEOUT_SECONDS}, max ${MAX_ASK_TIMEOUT_SECONDS})` },
  },
  required: ["action"],
} satisfies { [key: string]: Json };

const DESCRIPTION = [
  "Message other agent sessions.",
  "list: the sessions you can reach.",
  "send: deliver a message and return at once.",
  "ask: deliver a question and wait for the recipient's reply, which is the result.",
  "reply: answer an ask you received (`to` picks the asker when several wait).",
  "read: the full text of a received message by its id.",
].join(" ");

export const intercomTools: ToolFactory = (deps) => {
  const intercom: Intercom = { messages: [], openAsks: new Map(), callers: new Set() };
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
      return { text: formatPeers(await listPeers(deps, intercom), context.session) };
    case "send":
      return send(deps, intercom, input, context);
    case "ask":
      return ask(deps, intercom, input, context);
    case "reply":
      return { text: reply(intercom, input, context) };
    case "read":
      return { text: read(intercom, input, context) };
    default:
      throw new Error(`Unknown action ${JSON.stringify(input.action)}; expected list, send, ask, reply or read`);
  }
}

async function send(deps: ToolDeps, intercom: Intercom, input: { [key: string]: Json }, context: ToolContext): Promise<ToolResult> {
  const message = await deliver(deps, intercom, input, context, false);
  return { text: `Message ${message.id} sent to ${message.to}` };
}

async function ask(deps: ToolDeps, intercom: Intercom, input: { [key: string]: Json }, context: ToolContext): Promise<ToolResult> {
  const timeoutSeconds = askTimeoutSeconds(input.timeoutSeconds);
  const { promise: replyText, resolve: answer } = Promise.withResolvers<string>();
  const message = await deliver(deps, intercom, input, context, true, (delivered) => {
    intercom.openAsks.set(delivered.id, { message: delivered, answer });
  });
  try {
    const outcome = await waitForReply(replyText, timeoutSeconds, context.signal);
    if (outcome === "timedOut") {
      return { text: `No reply from ${message.to} to ask ${message.id} within ${timeoutSeconds} seconds`, isError: true };
    }
    return { text: `Reply from ${message.to}:\n\n${outcome.reply}` };
  } finally {
    intercom.openAsks.delete(message.id);
  }
}

function reply(intercom: Intercom, input: { [key: string]: Json }, context: ToolContext): string {
  const text = requiredString(input, "message");
  const openAsk = askToAnswer(intercom, context.session, optionalString(input, "to"));
  intercom.openAsks.delete(openAsk.message.id);
  openAsk.answer(text);
  return `Reply sent to ${openAsk.message.from}`;
}

function read(intercom: Intercom, input: { [key: string]: Json }, context: ToolContext): string {
  const messageId = requiredString(input, "messageId");
  const message = intercom.messages.find((held) => held.id === messageId && held.to === context.session);
  if (message === undefined) throw new Error(`No received message ${messageId} is held for this session`);
  const replyHint = intercom.openAsks.has(message.id) ? `\n\nTo answer, use intercom({action: "reply", message: "..."})` : "";
  return `From ${message.from}:\n\n${message.text}${replyHint}`;
}

/** Holds the message for its recipient, runs `beforeWake` (an ask opens there), then wakes the recipient. */
async function deliver(
  deps: ToolDeps,
  intercom: Intercom,
  input: { [key: string]: Json },
  context: ToolContext,
  isAsk: boolean,
  beforeWake: (message: Message) => void = () => {},
): Promise<Message> {
  const text = requiredString(input, "message");
  const peers = await listPeers(deps, intercom);
  const recipient = resolveRecipient(peers, requiredString(input, "to"));
  if (recipient.session === context.session) throw new Error("A session cannot message itself");
  const message: Message = { id: crypto.randomUUID().slice(0, 8), from: context.session, to: recipient.session, text, isAsk };
  hold(intercom, message);
  beforeWake(message);
  const sender = peers.find((peer) => peer.session === context.session);
  try {
    await deps.wake(recipient.session, wakeLine(message, sender?.title ?? null));
  } catch (error) {
    intercom.openAsks.delete(message.id);
    throw new Error(`Could not deliver to ${recipient.session}: ${error instanceof Error ? error.message : String(error)}`);
  }
  return message;
}

function hold(intercom: Intercom, message: Message): void {
  intercom.messages.push(message);
  const evictedCount = intercom.messages.length - MAX_HELD_MESSAGES;
  if (evictedCount > 0) intercom.messages.splice(0, evictedCount);
}

/** The whole message when it fits on one line, else a pointer to `read`. */
function wakeLine(message: Message, senderTitle: string | null): string {
  const sender = senderTitle === null ? message.from : `${senderTitle.slice(0, MAX_SENDER_NAME_LENGTH)} (${message.from})`;
  const kind = message.isAsk ? "Intercom ask" : "Intercom message";
  const replyHint = message.isAsk ? ` Answer with intercom({action: "reply", message: "..."}).` : "";
  const fullLine = `${kind} ${message.id} from ${sender}: ${message.text}${replyHint}`;
  const isSingleLine = !/[\r\n]/.test(message.text);
  if (isSingleLine && fullLine.length <= MAX_WAKE_LINE_LENGTH) return fullLine;
  const readHint = `Read it with intercom({action: "read", messageId: "${message.id}"}).`;
  return `${kind} ${message.id} from ${sender} (${message.text.length} characters). ${readHint}${replyHint}`.slice(0, MAX_WAKE_LINE_LENGTH);
}

async function waitForReply(
  replyText: Promise<string>,
  timeoutSeconds: number,
  signal: AbortSignal,
): Promise<{ reply: string } | "timedOut"> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timedOut = new Promise<"timedOut">((resolve) => {
    timer = setTimeout(() => resolve("timedOut"), timeoutSeconds * 1000);
  });
  const aborted = new Promise<never>((_, reject) => {
    if (signal.aborted) reject(new Error("The ask was cancelled"));
    signal.addEventListener("abort", () => reject(new Error("The ask was cancelled")), { once: true });
  });
  try {
    return await Promise.race([replyText.then((reply) => ({ reply })), timedOut, aborted]);
  } finally {
    clearTimeout(timer);
  }
}

function askToAnswer(intercom: Intercom, session: SessionId, asker: string | undefined): OpenAsk {
  const asksToMe = [...intercom.openAsks.values()].filter((open) => open.message.to === session);
  const candidates = asker === undefined ? asksToMe : asksToMe.filter((open) => open.message.from.startsWith(asker));
  if (candidates.length === 1) return candidates[0]!;
  if (candidates.length === 0) {
    throw new Error("No ask waits for a reply from this session; use send to message a session that no longer waits");
  }
  const askers = candidates.map((open) => open.message.from).join(", ");
  throw new Error(`Several asks wait for a reply (from ${askers}); name the asker in to`);
}

async function listPeers(deps: ToolDeps, intercom: Intercom): Promise<Peer[]> {
  const engineSessions = await deps.listSessions();
  const enginePeers = engineSessions.map((known: KnownSession): Peer => ({ ...known }));
  const engineIds = new Set(enginePeers.map((peer) => peer.session));
  const terminalPeers = [...intercom.callers]
    .filter((session) => !engineIds.has(session))
    .map((session): Peer => ({ session, title: null, workspace: null, status: null }));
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

function formatPeers(peers: Peer[], self: SessionId): string {
  if (peers.length === 0) return "No sessions";
  return peers.map((peer) => formatPeer(peer, peer.session === self)).join("\n");
}

function formatPeer(peer: Peer, isSelf: boolean): string {
  const name = peer.title === null ? peer.session : `${peer.title} (${peer.session})`;
  const workspace = peer.workspace === null ? "terminal session" : peer.workspace;
  const tags = [peer.status, isSelf ? "self" : null].filter((tag) => tag !== null);
  const tagText = tags.length > 0 ? ` [${tags.join(", ")}]` : "";
  return `• ${name} — ${workspace}${tagText}`;
}

function askTimeoutSeconds(value: Json | undefined): number {
  if (value === undefined || value === null) return DEFAULT_ASK_TIMEOUT_SECONDS;
  const isValid = typeof value === "number" && value > 0 && value <= MAX_ASK_TIMEOUT_SECONDS;
  if (!isValid) throw new Error(`timeoutSeconds must be a number above 0 and at most ${MAX_ASK_TIMEOUT_SECONDS}`);
  return value;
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
