// Package entry `harness-bridge/message-pools`: agents that share a pool message each other.
// - `openMessagePools` joins the store, the delivery and the agents' tool of this folder to one `MessagePools`, and
//   registers its delivery, which the tool server starts (`sessionDelivery.ts`)
// - Delivered messages are deleted after the retention time, at the opening and daily
// - Closing ends the delivery before the store, so that nothing is written to a closed store
// Consumes: the engine contract and the consumer's `PoolOwner`. Provides: `openMessagePools` and the public types of
// `types.ts`. Internal modules of this folder are not exported here.
import { type Engine, EngineError } from "../contract";
import { agentText } from "./agentText";
import { createDelivery } from "./delivery";
import { registerSessionDelivery } from "./sessionDelivery";
import { openMessageStore } from "./store";
import { createPoolTool } from "./tool";
import type { MessagePools, PoolOwner } from "./types";

export type {
  Address,
  MessageId,
  MessagePools,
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
 * Opens the pools of one message store; hand them to `createToolServer` as `messagePools`, with the same `engine`.
 * - `statePath`: file of the message store; its directory is created
 * - Rejects when the store cannot be read, or while other pools hold it open, also those of another process
 */
export async function openMessagePools(options: {
  owner: PoolOwner;
  engine: Engine;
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

  const delivery = createDelivery({
    owner,
    engine,
    store,
    async agentText(message) {
      if (toolName === undefined) throw new EngineError("invalid_input", "agents have no tool to answer with: call `tool` of the message pools");
      return agentText(message, { toolName, owner });
    },
  });
  pruneExpired();
  const pruneTimer = setInterval(pruneExpired, DAY_MS);

  const pools: MessagePools = {
    tool({ name }) {
      if (toolName !== undefined) throw new EngineError("invalid_input", `these message pools already have their tool, ${toolName}`);
      toolName = name;
      return createPoolTool({ name, owner, store, post: delivery.post });
    },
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
