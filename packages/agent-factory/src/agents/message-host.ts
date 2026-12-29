/**
 * The one holder of the machine's pool messages (contracts factory-pools and pools-build): harness-bridge's message
 * pools over one store file, opened by the tool server's process (`tool-server-runner.ts`) or inside a test.
 * - Every other process reaches it through `message-client.ts`, whose requests `answer` takes
 * - The kinds are joined to one `PoolOwner`: a pool belongs to the kind its name starts with, a session's seats are
 *   those of all kinds. A kind that rejects, or a pool of no given kind, makes the call reject: nothing is sent back
 *   or shown as empty because the truth could not be found out
 * - `data.author` is taken out of what an agent sends, so a stored one was set by the factory
 * - Every failure of `answer` is a `FactoryError`: `refused`, `invalid` or `failed`
 * - The store is locked while open: a second host on the same `stateDir` rejects until `close`
 */
import { join } from "node:path";
import { EngineError, type Engine, type SessionId } from "harness-bridge";
import { openMessagePools, type Address, type MessagePools, type MessageId, type MessageRecord, type NewPoolMessage, type PoolMessage, type PoolOwner, type PostAddress } from "harness-bridge/message-pools";
import type { Tool } from "harness-bridge/tools";
import { errorText, FactoryError, isRecord, type FactoryErrorCode } from "../base/util.ts";
import { answeringCall, type PoolKind } from "./messages.ts";
import { MESSAGE_TOOL_NAME } from "./session-figures.ts";
import { MESSAGE_STORE_FILE } from "./tool-server.ts";

/** What `message-client.ts` asks of the host. `callPoolTool` is the only one whose repetition could store twice. */
export type MessageRequest =
  | { op: "pendingMessages"; post: PostAddress }
  | { op: "confirmMessages"; post: PostAddress; ids: MessageId[] }
  | { op: "postMessage"; message: NewPoolMessage & { id: MessageId } }
  | { op: "openQuestions"; to: Address }
  | { op: "pendingPosts" }
  | { op: "messageHistory" }
  | { op: "standingChanged"; address: Address }
  | { op: "callPoolTool"; session: string; input: unknown };

/** An undelivered message with what its agent reads. `isLateReturn`: it starts no turn. */
export type PendingMessage = { message: PoolMessage; text: string; summary: string; isLateReturn: boolean };

/** A stored message without what it says. */
export type MessageTrace = Omit<MessageRecord, "message"> & { id: MessageId; kind: PoolMessage["kind"]; pool: string; from: Address; to: Address; at: string; question: MessageId | null };

export type MessageHost = {
  /** For the one tool server that pushes messages into the threads addressed by their id. */
  pools: MessagePools;
  /** `intercom`, for both tool servers. */
  tool: Tool;
  /** Answers one request of the client. */
  answer(request: MessageRequest): Promise<unknown>;
  close(): Promise<void>;
};

export async function openMessageHost(options: {
  kinds: readonly PoolKind[];
  engine: Engine;
  stateDir: string;
  /**
   * Called for each stored message to a post, once its kind's first `onStored` call ended. A hint: not repeated after a
   * restart, and called again when the kind's failed call is repeated.
   */
  arrived?: (message: PoolMessage) => void;
}): Promise<MessageHost> {
  const { kinds, engine, stateDir, arrived } = options;
  const pools = await openMessagePools({
    owner: joinedOwner(kinds, arrived),
    engine,
    statePath: join(stateDir, MESSAGE_STORE_FILE),
    toolName: MESSAGE_TOOL_NAME,
    // A supervisor thread also holds gigachad's `intercom`.
    nameInTexts: `the factory's ${MESSAGE_TOOL_NAME}`,
    // A chat that owns a plan need not hold the factory's `intercom`.
    answeringCall,
  });
  const tool: MessagePools["tool"] = { ...pools.tool, call: (input, context) => pools.tool.call(withoutAuthor(input), context) };

  async function pendingMessages(post: PostAddress): Promise<PendingMessage[]> {
    const messages = await pools.pending(post);
    return Promise.all(messages.map(async (message) => ({ message, ...(await pools.textOf(message)), isLateReturn: pools.isLateReturn(message) })));
  }

  async function callPoolTool(session: string, input: unknown): Promise<{ text: string; isError: boolean }> {
    if (!isRecord(input)) throw new FactoryError("invalid", `the input of ${MESSAGE_TOOL_NAME} must be an object`);
    const { text, isError = false } = await tool.call(input as Parameters<Tool["call"]>[0], { session: session as SessionId });
    return { text, isError };
  }

  async function run(request: MessageRequest): Promise<unknown> {
    switch (request.op) {
      case "pendingMessages":
        return pendingMessages(request.post);
      case "confirmMessages":
        return pools.confirm(request.post, request.ids);
      case "postMessage":
        return pools.post(request.message);
      case "openQuestions":
        return pools.openQuestions(request.to);
      case "pendingPosts":
        return pools.pendingPosts();
      case "messageHistory":
        return (await pools.history()).map(traceOf);
      case "standingChanged":
        return pools.standingChanged(request.address);
      case "callPoolTool":
        return callPoolTool(request.session, request.input);
      default:
        throw new FactoryError("invalid", `unknown message request ${(request as { op: unknown }).op}`);
    }
  }

  return {
    pools,
    tool,
    answer: (request) =>
      run(request).catch((error: unknown) => {
        throw factoryErrorOf(error);
      }),
    close: () => pools.close(),
  };
}

function traceOf({ message, outcome, settledAt }: MessageRecord): MessageTrace {
  const { id, kind, pool, from, to, at } = message;
  return { id, kind, pool, from, to, at, question: message.kind === "answer" ? message.question : null, outcome, settledAt };
}

function joinedOwner(kinds: readonly PoolKind[], arrived?: (message: PoolMessage) => void): PoolOwner {
  function kindOf(pool: string): PoolKind {
    const kind = kinds.find(({ name }) => pool.startsWith(`${name}/`));
    if (kind === undefined) throw new FactoryError("failed", `no kind of pool here knows "${pool}"`);
    return kind;
  }

  return {
    seatsOf: async (session) => (await Promise.all(kinds.map((kind) => kind.seatsOf(session)))).flat(),
    members: async (pool, viewer) => kindOf(pool).members(pool, viewer),
    standing: async (pool, address) => kindOf(pool).standing(pool, address),
    async onStored(message) {
      try {
        await kindOf(message.pool).onStored?.(message);
      } finally {
        if (message.to.startsWith("post:")) arrived?.(message);
      }
    },
  };
}

function withoutAuthor(input: Parameters<Tool["call"]>[0]): Parameters<Tool["call"]>[0] {
  const { data } = input;
  if (!isRecord(data)) return input;
  const { author: _author, ...rest } = data;
  return { ...input, data: rest };
}

function factoryErrorOf(error: unknown): FactoryError {
  if (error instanceof FactoryError) return error;
  return new FactoryError(error instanceof EngineError ? codeOf(error) : "failed", errorText(error));
}

function codeOf({ code }: EngineError): FactoryErrorCode {
  if (code === "conflict") return "refused";
  return code === "invalid_input" ? "invalid" : "failed";
}
