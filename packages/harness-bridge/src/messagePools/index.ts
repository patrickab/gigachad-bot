// Package entry `harness-bridge/message-pools`: agents that share a pool message each other.
// - `openMessagePools` joins the store, the delivery and the agents' tool of this folder to one `MessagePools`, and
//   registers its delivery, which the tool server starts (`sessionDelivery.ts`)
// - Delivered messages are deleted after the retention time, at the opening and daily
// - What the program itself writes with `post` takes the way of the tool's messages, after a check (`newMessage.ts`)
// - Closing ends the delivery before the store, so that nothing is written to a closed store
// Consumes: the engine contract and the consumer's `PoolOwner`. Provides: `openMessagePools`,
// `poolToolListing` and the public types of `types.ts`. Internal modules of this folder are not exported here.
import { type Engine, EngineError } from "../contract";
import { type AgentText, agentText } from "./agentText";
import { createDelivery } from "./delivery";
import { checkedMessage } from "./newMessage";
import { registerSessionDelivery } from "./sessionDelivery";
import { openMessageStore } from "./store";
import { createPoolTool } from "./tool";
import type { MessagePools, PoolMessage, PoolOwner } from "./types";

export { poolToolListing } from "./tool";

export type {
  Address,
  MessageId,
  MessagePools,
  NewPoolMessage,
  Pool,
  PoolMember,
  PoolMessage,
  PoolOwner,
  PostAddress,
  Seat,
  Standing,
} from "./types";

const DAY_MS = 24 * 60 * 60 * 1000;
const RETENTION_MS = 30 * DAY_MS;

/**
 * Opens the pools of one message store. To reach sessions by their own id, hand them to `createToolServer` as
 * `messagePools`, with the same `engine`; posts need no tool server.
 * - `statePath`: file of the message store; its directory is created
 * - Rejects when the store cannot be read, or while other pools hold it open, also those of another process
 */
export async function openMessagePools(options: {
  owner: PoolOwner;
  engine: Pick<Engine, "injectContext">;
  statePath: string;
}): Promise<MessagePools> {
  const { owner, engine, statePath } = options;
  const store = await openMessageStore(statePath);
  let toolName: string | undefined;

  function pruneExpired(): void {
    try {
      store.prune(new Date(Date.now() - RETENTION_MS));
    } catch (error) {
      console.error(`Old messages of ${statePath} could not be deleted, which is repeated in a day:`, error);
    }
  }

  async function textOf(message: PoolMessage): Promise<AgentText> {
    if (toolName === undefined) throw new EngineError("invalid_input", "agents have no tool to answer with: call `tool` of the message pools");
    return agentText(message, { toolName, owner });
  }

  const delivery = createDelivery({ owner, engine, store, agentText: textOf });
  pruneExpired();
  const pruneTimer = setInterval(pruneExpired, DAY_MS);

  const pools: MessagePools = {
    tool({ name }) {
      if (toolName !== undefined) throw new EngineError("invalid_input", `these message pools already have their tool, ${toolName}`);
      toolName = name;
      return createPoolTool({ name, owner, store, post: delivery.post });
    },
    post: async (message) => delivery.post(checkedMessage(message)),
    openQuestions: delivery.openQuestions,
    pendingPosts: delivery.pendingPosts,
    textOf,
    pending: delivery.pending,
    confirm: delivery.confirmPost,
    standingChanged: delivery.standingChanged,
    async close() {
      clearInterval(pruneTimer);
      await delivery.close();
      store.close();
    },
  };
  registerSessionDelivery(pools, delivery);
  return pools;
}
