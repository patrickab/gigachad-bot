// Package entry `harness-bridge/message-pools`: agents that share a pool message each other.
import type { Engine } from "../contract";
import { agentText } from "./agentText";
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
 * - `toolName`: the name of the agents' tool, which the texts agents read mention
 * - Rejects when the store cannot be read, or while other pools hold it open, also those of another process
 */
export async function openMessagePools(options: {
  owner: PoolOwner;
  engine: Pick<Engine, "injectContext">;
  statePath: string;
  toolName: string;
}): Promise<MessagePools> {
  const { owner, engine, statePath, toolName } = options;
  const store = await openMessageStore(statePath);

  function pruneExpired(): void {
    try {
      store.prune(new Date(Date.now() - RETENTION_MS));
    } catch (error) {
      console.error(`Old messages of ${statePath} could not be deleted, which is repeated in a day:`, error);
    }
  }

  const textOf = (message: PoolMessage) => agentText(message, { toolName, owner });

  const delivery = createDelivery({ owner, engine, store, agentText: textOf });
  pruneExpired();
  const pruneTimer = setInterval(pruneExpired, DAY_MS);

  const pools: MessagePools = {
    tool: createPoolTool({ name: toolName, owner, store, post: delivery.post }),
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
