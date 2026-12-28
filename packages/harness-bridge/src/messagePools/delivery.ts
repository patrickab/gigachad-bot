// Moves the stored messages of the message pools: to sessions, back to their senders, and to the owner's reaction.
// - A message leaves its inbox only once its recipient holds it, so a crash anywhere leads to a repeat, never a loss;
//   the injection's key and the client's message id make the repeat harmless
// - Each address has one attempt at a time, independent of every other address
// - Anything that failed is found again in the store by a repeating look, not remembered here
// - Every await can span `close`: `ensureOpen` stands between it and the next call or write
// Consumes: the store (`store.ts`), the owner of the pools, `Engine.injectContext` with a key, and the tool server's
// `SessionTransport`. Provides: `Delivery`, on which the tool and `openMessagePools` build.
import { type Engine, EngineError, type SessionId } from "../contract";
import type { SessionDelivery, SessionTransport } from "./sessionDelivery";
import { type MessageDraft, type MessageStore, type Question, StoredMessageError, UnknownMessageError } from "./store";
import type { Address, MessageId, PoolMessage, PoolOwner, PostAddress } from "./types";

const DEFAULT_RETRY_INTERVAL_MS = 30_000;

export interface Delivery extends SessionDelivery {
  /**
   * Stores a message, waits for the first call of its reaction and starts its delivery. A draft whose id is stored
   * already only waits for that call and answers the stored message.
   */
  post(draft: MessageDraft): Promise<PoolMessage>;
  /** Questions to `address` that have no answer and did not go back, oldest first, delivered or not. */
  openQuestions(address: Address): Promise<Question[]>;
  /** Every post that has undelivered messages now. */
  pendingPosts(): Promise<PostAddress[]>;
  /** Undelivered messages of a post, oldest first. Rejects when the owner cannot tell the post's standing. */
  pending(post: PostAddress): Promise<PoolMessage[]>;
  /** Records messages of `post` as delivered. Idempotent; an id that is none of this post's rejects and records nothing. */
  confirmPost(post: PostAddress, ids: readonly MessageId[]): Promise<void>;
  /** The undelivered messages of `address` are looked at now. */
  standingChanged(address: Address): void;
  /** Ends all calls and writes without waiting for calls under way; idempotent. The store stays open. */
  close(): Promise<void>;
}

export function createDelivery(options: {
  owner: PoolOwner;
  engine: Pick<Engine, "injectContext">;
  store: MessageStore;
  agentText(message: PoolMessage): Promise<{ text: string; summary: string }>;
  /** Longest time until a failed attempt or reaction is repeated; default at most 60 s. */
  retryIntervalMs?: number;
}): Delivery {
  const { owner, engine, store, agentText, retryIntervalMs = DEFAULT_RETRY_INTERVAL_MS } = options;

  let isClosed = false;
  let isStarted = false;
  /** Set between `start` and `stop`: only then sessions are reached. */
  let transport: SessionTransport | undefined;

  const addressesUnderWay = new Set<Address>();
  const addressesToRepeat = new Set<Address>();

  let lastFirstCall: Promise<unknown> = Promise.resolve();
  /** First calls that have not ended; each answers false when the pools closed before its turn. */
  const firstCalls = new Map<MessageId, Promise<boolean>>();
  let isRepeatingReactions = false;

  function ensureOpen(): void {
    if (isClosed) throw new EngineError("unavailable", "The message pools are closed, this call stored nothing");
  }

  /** Runs `access`, a single step on the store; what the store's file refuses reads as `unavailable`. */
  function onOpenStore<Result>(access: () => Result): Result {
    ensureOpen();
    try {
      return access();
    } catch (error) {
      if (error instanceof EngineError || error instanceof UnknownMessageError) throw error;
      throw new EngineError("unavailable", `The message store failed, this call stored nothing: ${(error as Error).message}`);
    }
  }

  // Reactions

  async function callReaction(message: PoolMessage): Promise<void> {
    try {
      await owner.onStored?.(message);
      if (!isClosed) store.markReacted(message.id);
    } catch (error) {
      console.error(`The reaction to pool message ${message.id} failed and is repeated:`, error);
    }
  }

  /** Calls the reaction after those of all earlier messages; answers false when the pools closed before its turn. */
  function callFirstReaction(message: PoolMessage): Promise<boolean> {
    const firstCall = lastFirstCall.then(async () => {
      if (isClosed) return false;
      await callReaction(message);
      firstCalls.delete(message.id);
      return true;
    });
    firstCalls.set(message.id, firstCall);
    lastFirstCall = firstCall;
    return firstCall;
  }

  /** Runs beside the first calls, so that a reaction that keeps failing or hangs holds back no new message. */
  async function repeatFailedReactions(): Promise<void> {
    if (isRepeatingReactions) return;
    isRepeatingReactions = true;
    try {
      const failed = store.withoutReaction().filter((message) => !firstCalls.has(message.id));
      for (const message of failed) {
        if (isClosed) return;
        await callReaction(message);
      }
    } finally {
      isRepeatingReactions = false;
    }
  }

  /** Answers whether the reaction was called. */
  async function reactThenDeliver(message: PoolMessage): Promise<boolean> {
    const wasCalled = await callFirstReaction(message);
    void lookAt(message.to);
    return wasCalled;
  }

  // Returns

  function sendBack(message: PoolMessage, inCharge: Address | null): void {
    if (message.kind === "returned") {
      store.drop(message.id);
      console.error(`Pool message ${message.original} is dropped: its recipient and its sender ${message.to} ended`);
      return;
    }
    const returned = store.returnToSender(message.id, inCharge);
    // Not awaited: `pending` gets here from within a reaction, which would wait for itself.
    if (returned !== undefined) void reactThenDeliver(returned);
  }

  /**
   * Sends back what `address` can no longer receive and answers the rest, oldest first. Messages stored meanwhile are
   * left out, as nobody asked for their standing.
   */
  async function deliverableMessages(address: Address): Promise<PoolMessage[]> {
    const inbox = onOpenStore(() => store.undelivered(address));
    const pools = new Set(inbox.map((message) => message.pool));
    for (const pool of pools) {
      const standing = await owner.standing(pool, address);
      ensureOpen();
      if (standing.state === "member") continue;
      const inCharge = standing.state === "ended" ? standing.inCharge : null;
      for (const message of inbox) {
        if (message.pool === pool) onOpenStore(() => sendBack(message, inCharge));
      }
    }
    const inboxIds = new Set(inbox.map((message) => message.id));
    return onOpenStore(() => store.undelivered(address)).filter((message) => inboxIds.has(message.id));
  }

  // Delivery

  /** Delivers to an engine session until its inbox is empty; offers any other session its oldest message. */
  async function deliverTo(address: Address): Promise<void> {
    while (true) {
      const [message] = await deliverableMessages(address);
      if (message === undefined || isPost(address) || transport === undefined) return;

      const content = await agentText(message);
      ensureOpen();
      if (transport === undefined) return;
      const wasConfirmedMeanwhile = store.undelivered(address)[0]?.id !== message.id;
      if (wasConfirmedMeanwhile) continue;

      if (!transport.isEngineSession(address)) {
        transport.offer(address, { id: message.id, ...content });
        return;
      }
      await engine.injectContext(address, {
        ...content,
        outcome: "info",
        source: { kind: "toolServer", server: transport.serverName },
        react: true,
        key: message.id,
      });
      ensureOpen();
      store.markDelivered(address, [message.id]);
    }
  }

  /** Never rejects. With an attempt under way, one more follows it. */
  async function lookAt(address: Address): Promise<void> {
    addressesToRepeat.add(address);
    if (addressesUnderWay.has(address)) return;

    addressesUnderWay.add(address);
    while (!isClosed && addressesToRepeat.delete(address)) {
      try {
        await deliverTo(address);
      } catch (error) {
        if (!isClosed) console.error(`Delivering pool messages to ${address} failed and is repeated:`, error);
      }
    }
    addressesUnderWay.delete(address);
  }

  function lookAtAllAddresses(): void {
    for (const address of store.addressesWithUndelivered()) void lookAt(address);
  }

  async function repeatWhatFailed(): Promise<void> {
    try {
      lookAtAllAddresses();
      await repeatFailedReactions();
    } catch (error) {
      console.error("The message store could not be read, which is repeated:", error);
    }
  }

  for (const message of store.withoutReaction()) void callFirstReaction(message);
  const retryTimer = setInterval(() => void repeatWhatFailed(), retryIntervalMs);

  return {
    async post(draft) {
      const { message, isNew } = onOpenStore(() => {
        // Before `append`, which refuses to repeat an answer because its question is closed.
        const stored = draft.id === undefined ? undefined : store.find(draft.id);
        return { message: stored ?? store.append(draft), isNew: stored === undefined };
      });
      const wasReactionCalled = isNew ? await reactThenDeliver(message) : await (firstCalls.get(message.id) ?? true);
      if (!wasReactionCalled) {
        throw new StoredMessageError(`The message pools closed; message ${message.id} is stored and delivered later`);
      }
      return message;
    },

    async openQuestions(address) {
      return onOpenStore(() => store.openQuestions(address));
    },

    async pendingPosts() {
      return onOpenStore(() => store.addressesWithUndelivered()).filter(isPost);
    },

    async pending(post) {
      ensureOpen();
      return deliverableMessages(post);
    },

    async confirmPost(post, ids) {
      onOpenStore(() => store.markDelivered(post, ids));
    },

    standingChanged(address) {
      void lookAt(address);
    },

    start(sessionTransport) {
      if (isStarted) throw new EngineError("invalid_input", "these message pools already belong to a tool server");
      isStarted = true;
      if (isClosed) return;
      transport = sessionTransport;
      lookAtAllAddresses();
    },

    streamOpened(session) {
      void lookAt(session);
    },

    confirm(session, id) {
      if (isPost(session)) return "unknown";
      ensureOpen();
      try {
        store.markDelivered(session, [id]);
      } catch (error) {
        if (error instanceof UnknownMessageError) return "unknown";
        throw error;
      }
      void lookAt(session);
      return "recorded";
    },

    stop() {
      transport = undefined;
    },

    async close() {
      isClosed = true;
      transport = undefined;
      clearInterval(retryTimer);
    },
  };
}

function isPost(address: Address): address is PostAddress {
  return address.startsWith("post:");
}
