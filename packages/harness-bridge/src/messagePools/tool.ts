// The one tool through which agents use their pools: list, send, ask, reply, read.
// - The sender is the seat of the calling session; no input names it
// - No action waits: an answer arrives later as a message
// - Writes only through `post`, reads the store and the owner; every refusal says what to do instead
// - The tool's description and texts are all an agent knows about pools
// Consumes: `PoolOwner` (types.ts), the store (store.ts) and `agentText` (agentText.ts). The pools serve it as
// `MessagePools.tool`; `poolToolListing` is its listing alone, for a program that offers it without a tool server.
import type { Json, SessionId } from "../contract";
import type { Tool, ToolResult } from "../tools/types";
import { agentText } from "./agentText";
import { type MessageDraft, type MessageStore, type Question, QuestionClosedError, StoredMessageError } from "./store";
import type { Address, PoolMember, PoolMessage, PoolOwner, Seat } from "./types";

const MAX_LISTED_MEMBERS = 30;

type Input = { [key: string]: Json };
type Candidate = { seat: Seat; member: PoolMember };
type PoolToolOptions = {
  name: string;
  owner: PoolOwner;
  store: MessageStore;
  /** Stores a message, waits for the first call of its reaction and starts its delivery. */
  post(draft: MessageDraft): Promise<PoolMessage>;
};

/** A call the agent has to change; its message says how. */
class Refusal extends Error {}

const INPUT_SCHEMA = {
  type: "object",
  properties: {
    action: { type: "string", enum: ["list", "send", "ask", "reply", "read"] },
    to: {
      type: "string",
      description: "send, ask: the recipient's address, name or address prefix. reply: the asker's address or its prefix, when several questions are open",
    },
    message: { type: "string", description: "send, ask, reply: the text" },
    default: {
      type: "string",
      description: "ask: what you do until the answer comes. Required unless the recipient is marked [above you] in list",
    },
    data: { description: "send, ask, reply: structured JSON to go with the text" },
    messageId: { type: "string", description: "read: the id of a message to you. reply: the id of the question you answer; it decides over `to`" },
    query: { type: "string", description: "list: search all members by name, detail or address" },
    pool: { type: "string", description: "The pool's name; needed only when you are in several pools and `to` does not decide" },
  },
  required: ["action"],
} satisfies Input;

const DESCRIPTION = [
  "Message the other members of your pools: groups of agents that work together.",
  "list: your pools, their members and when to contact each; `query` also finds members a plain list leaves out.",
  "send: store a message for a member and return at once.",
  "ask: store a question and return at once. The answer arrives later as a message, so go on with your default or end your turn: never wait or poll for it.",
  "Give `default`, what you do until answered; only to a member marked [above you] may you leave it out, and then your work may be paused until the answer.",
  "reply: answer a question you received (`messageId` names it).",
  "read: the whole text of a message to you by its id.",
].join(" ");

/** Name, description and input schema of the pool tool, for a program that offers it without a tool server. */
export function poolToolListing(name: string): Pick<Tool, "name" | "description" | "inputSchema"> {
  return { name, description: DESCRIPTION, inputSchema: INPUT_SCHEMA };
}

export function createPoolTool(options: PoolToolOptions): Tool {
  return {
    ...poolToolListing(options.name),
    call: async (input, context) => {
      try {
        return { text: await runAction(options, context.session, input) };
      } catch (error) {
        return errorResult(error);
      }
    },
  };
}

function errorResult(error: unknown): ToolResult {
  if (error instanceof Refusal) return { text: error.message, isError: true };
  const problem = error instanceof Error ? error.message : String(error);
  const advice = error instanceof StoredMessageError ? "Do not send it again" : "Try it again later";
  return { text: `The call failed: ${problem}. ${advice}`, isError: true };
}

async function runAction(options: PoolToolOptions, session: SessionId, input: Input): Promise<string> {
  const { action } = input;
  if (action !== "list" && action !== "send" && action !== "ask" && action !== "reply" && action !== "read") {
    throw new Refusal(`Unknown action ${JSON.stringify(action)}; use list, send, ask, reply or read`);
  }
  const seats = await options.owner.seatsOf(session);
  if (seats.length === 0) throw new Refusal("You are in no pool, so you can message nobody with this tool; go on without it");

  switch (action) {
    case "list":
      return list(options.owner, namedSeats(seats, input), optionalString(input, "query"));
    case "send":
      return send(options, namedSeats(seats, input), input);
    case "ask":
      return ask(options, namedSeats(seats, input), input);
    case "reply":
      return reply(options, namedSeats(seats, input), input);
    case "read":
      return read(options, seats, input);
  }
}

/** The seat in the call's `pool`, or without one every seat. */
function namedSeats(seats: Seat[], input: Input): Seat[] {
  const pool = optionalString(input, "pool");
  if (pool === undefined) return seats;
  const named = seats.filter((seat) => seat.pool.name === pool);
  if (named.length > 0) return named;
  const own = seats.map((seat) => `"${seat.pool.name}"`).join(", ");
  throw new Refusal(`You are not in a pool "${pool}"; name one of yours (${own}) or leave \`pool\` out`);
}

async function list(owner: PoolOwner, seats: Seat[], query: string | undefined): Promise<string> {
  const pools = await Promise.all(
    seats.map(async (seat) => ({ seat, members: await owner.members(seat.pool.name, seat.address) })),
  );
  // A caller can have many pools with nobody to contact or no match: none of those gets a section.
  if (query !== undefined) {
    const matching = pools.filter(({ members }) => members.some((member) => matchesQuery(member, query)));
    if (matching.length === 0) return `No member matches "${query}"; list without query shows the members`;
    return matching.map(({ seat, members }) => formatPool(seat, members, query)).join("\n\n");
  }
  const shownPools = pools.filter(({ seat, members }) => hasOtherListedMember(seat, members));
  const sections = shownPools.map(({ seat, members }) => formatPool(seat, members, query));
  const hiddenPoolCount = pools.length - shownPools.length;
  if (hiddenPoolCount > 0) {
    sections.push(`Pools not shown, as nobody but you is listed there: ${hiddenPoolCount}; find their members with query`);
  }
  return sections.join("\n\n");
}

function hasOtherListedMember(seat: Seat, members: PoolMember[]): boolean {
  return members.some((member) => member.address !== seat.address && !member.isListedOnQueryOnly);
}

function formatPool(seat: Seat, members: PoolMember[], query: string | undefined): string {
  const matches = members.filter((member) => (query === undefined ? !member.isListedOnQueryOnly : matchesQuery(member, query)));
  const listed = matches.slice(0, MAX_LISTED_MEMBERS);
  const lines = [`Pool "${seat.pool.name}": ${seat.pool.purpose}`, `You are ${seat.address} here.`];
  lines.push(...listed.map((member) => formatMember(member, member.address === seat.address)));
  if (query === undefined) {
    const hiddenCount = members.length - listed.length;
    if (hiddenCount > 0) lines.push(`${hiddenCount} more not shown; find them with query`);
  } else {
    const hiddenCount = matches.length - listed.length;
    if (hiddenCount > 0) lines.push(`${hiddenCount} more match; narrow the query`);
  }
  return lines.join("\n");
}

function matchesQuery(member: PoolMember, query: string): boolean {
  const loweredQuery = query.toLowerCase();
  return [member.name, member.detail, member.address].some((text) => text?.toLowerCase().includes(loweredQuery));
}

function formatMember(member: PoolMember, isCaller: boolean): string {
  const name = member.name === null ? member.address : `${member.name} (${member.address})`;
  const callerTag = isCaller ? " [you]" : "";
  const aboveTag = member.isAboveViewer && !isCaller ? " [above you]" : "";
  const detail = member.detail === undefined ? "" : `\n    ${member.detail}`;
  return `• ${name}${callerTag}${aboveTag} — ${member.role}${detail}`;
}

async function send(options: PoolToolOptions, seats: Seat[], input: Input): Promise<string> {
  const text = requiredString(input, "message");
  const { seat, member } = await resolveRecipient(options.owner, seats, requiredString(input, "to"));
  const message = await options.post({ kind: "message", ...addressed(seat, member.address, text, input) });
  return `Message ${message.id} stored for ${member.address}; it is delivered without your doing`;
}

async function ask(options: PoolToolOptions, seats: Seat[], input: Input): Promise<string> {
  const text = requiredString(input, "message");
  const fallback = optionalString(input, "default") ?? null;
  const { seat, member } = await resolveRecipient(options.owner, seats, requiredString(input, "to"));
  if (fallback === null && !member.isAboveViewer) {
    throw new Refusal(
      `${member.address} is not above you, so a question to it must not hold you up: give \`default\`, what you do until the answer comes`,
    );
  }
  const draft = addressed(seat, member.address, text, input);
  const question = await options.post({ kind: "question", default: fallback, ...draft });
  return `Question ${question.id} stored for ${member.address}. The answer arrives later as a message: do not wait or poll for it`;
}

/** The fields every new message has, from the caller's seat. */
function addressed(seat: Seat, to: Address, text: string, input: Input) {
  const data = input.data === undefined || input.data === null ? {} : { data: input.data };
  return { pool: seat.pool.name, from: seat.address, to, text, ...data };
}

/** The one member `to` names: by exact address, else exact name, else address prefix. */
async function resolveRecipient(owner: PoolOwner, seats: Seat[], to: string): Promise<Candidate> {
  const memberLists = seats.map(async (seat) => {
    const members = await owner.members(seat.pool.name, seat.address);
    return members.map((member): Candidate => ({ seat, member }));
  });
  const candidates = (await Promise.all(memberLists)).flat();

  const loweredTo = to.toLowerCase();
  let matches = candidates.filter(({ member }) => member.address === to);
  if (matches.length === 0) matches = candidates.filter(({ member }) => member.name?.toLowerCase() === loweredTo);
  if (matches.length === 0) {
    // Before the prefix: an ended address must not reach another one that merely starts with it.
    await refuseEndedAddress(owner, seats, to as Address);
    matches = candidates.filter(({ member }) => member.address.startsWith(to));
  }

  const [match, ...otherMatches] = matches;
  if (match === undefined) throw new Refusal(`No member matches "${to}"; list shows whom you can reach`);
  if (matches.every(({ seat, member }) => member.address === seat.address)) {
    throw new Refusal(`"${to}" is yourself; name another member, list shows them`);
  }
  if (otherMatches.length > 0) {
    const found = matches.map(({ seat, member }) => `${member.address} in pool "${seat.pool.name}"`).join(", ");
    throw new Refusal(
      `"${to}" matches several members: ${found}. Give the exact address as \`to\`, and \`pool\` when it is in several of your pools`,
    );
  }
  return match;
}

async function refuseEndedAddress(owner: PoolOwner, seats: Seat[], address: Address): Promise<void> {
  for (const seat of seats) {
    const standing = await owner.standing(seat.pool.name, address);
    if (standing.state !== "ended") continue;
    const successor =
      standing.inCharge === null
        ? "nobody is in charge in its place, so go on without it"
        : `${standing.inCharge} is in charge now, contact that one instead`;
    throw new Refusal(`${address} has ended: ${successor}`);
  }
}

async function reply(options: PoolToolOptions, seats: Seat[], input: Input): Promise<string> {
  const text = requiredString(input, "message");
  const question = questionToAnswer(options.store, seats, optionalString(input, "messageId"), optionalString(input, "to"));
  const standing = await options.owner.standing(question.pool, question.from);
  if (standing.state !== "member") {
    const successor = standing.state === "ended" ? standing.inCharge : null;
    const instead = successor === null ? "nobody is in charge in its place" : `send it to ${successor} if it still matters`;
    throw new Refusal(`The asker ${question.from} is gone, so question ${question.id} takes no answer; ${instead}`);
  }
  const data = input.data === undefined || input.data === null ? {} : { data: input.data };
  try {
    await options.post({
      kind: "answer",
      question: question.id,
      pool: question.pool,
      from: question.to,
      to: question.from,
      text,
      ...data,
    });
  } catch (error) {
    if (error instanceof QuestionClosedError) throw notOpen(question.id);
    throw error;
  }
  return `Answer to question ${question.id} stored for ${question.from}`;
}

/** The open question to one of the caller's seats that `messageId` names, or else the only one `asker` leaves. */
function questionToAnswer(store: MessageStore, seats: Seat[], messageId: string | undefined, asker: string | undefined): Question {
  const questionsToMe = seats.flatMap((seat) =>
    store.openQuestions(seat.address).filter((question) => question.pool === seat.pool.name),
  );
  if (messageId !== undefined) {
    const named = questionsToMe.find((question) => question.id === messageId);
    if (named === undefined) throw notOpen(messageId);
    return named;
  }
  const candidates = questionsToMe.filter((question) => question.from.startsWith(asker ?? ""));
  const [candidate, ...otherCandidates] = candidates;
  if (candidate === undefined) {
    throw new Refusal("No such open question waits for you; use send to message a member");
  }
  if (otherCandidates.length > 0) {
    const found = candidates.map((question) => `${question.id} from ${question.from}`).join(", ");
    throw new Refusal(`Several questions are open (${found}); name one in messageId`);
  }
  return candidate;
}

function notOpen(questionId: string): Refusal {
  return new Refusal(
    `No open question ${questionId} waits for you: it was answered or went back, or the id is wrong; use send to message its sender`,
  );
}

async function read(options: PoolToolOptions, seats: Seat[], input: Input): Promise<string> {
  const messageId = requiredString(input, "messageId");
  const message = options.store.find(messageId);
  const isToCaller = seats.some((seat) => seat.address === message?.to && seat.pool.name === message.pool);
  if (message === undefined || !isToCaller) {
    throw new Refusal(`No message ${messageId} to you is held; check the id, read only shows messages addressed to you`);
  }
  const { text } = await agentText(message, { toolName: options.name, owner: options.owner });
  return text;
}

function requiredString(input: Input, key: string): string {
  const value = optionalString(input, key);
  if (value === undefined) throw new Refusal(`${String(input.action)} needs \`${key}\`, a non-empty string; add it`);
  return value;
}

function optionalString(input: Input, key: string): string | undefined {
  const value = input[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "string" || value.length === 0) throw new Refusal(`\`${key}\` must be a non-empty string; correct it or leave it out`);
  return value;
}
