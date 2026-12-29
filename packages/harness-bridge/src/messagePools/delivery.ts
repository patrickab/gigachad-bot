// Moves the stored messages of the message pools: to sessions, back to their senders, and to the owner's reaction.
// What failed is repeated, and a message leaves its inbox only once its recipient holds it.
import { type Engine, EngineError, type SessionId } from "../contract";
import type { SessionDelivery, SessionTransport } from "./sessionDelivery";
import { type MessageDraft, type MessageStore, type Question, StoredMessageError, UnknownMessageError } from "./store";
import type { Address, MessageId, MessageRecord, PoolMessage, PoolOwner, PostAddress } from "./types";

const DEFAULT_RETRY_INTERVAL_MS = 30_000;
/** A message that comes back later than this tells its sender nothing it still waits for. */
const LATE_RETURN_MS = 24 * 60 * 60 * 1000;

export interface Delivery extends SessionDelivery {
  /**
   * Stores a message, waits for the first call of its reaction and starts its delivery. A draft whose id is stored
   * already only waits for that call and answers the stored message.
   */
  post(draft: MessageDraft): Promise<PoolMessage>;
  openQuestions(address: Address): Promise<Question[]>;
  pendingPosts(): Promise<PostAddress[]>;
  history(): Promise<MessageRecord[]>;
  pending(post: PostAddress): Promise<PoolMessage[]>;
  isLateReturn(message: PoolMessage): boolean;
  confirmPost(post: PostAddress, ids: readonly MessageId[]): Promise<void>;
  standingChanged(address: Address): void;
  /** Ends all calls and writes without waiting for calls under way; idempotent. The store stays open. */
  close(): Promise<void>;
}

export function createDelivery(options: {
  owner: PoolOwner;
  engine: Pick<Engine, "injectContext">;
  store: MessageStore;
  agentText(message: PoolMessage): Promise<{ text: string; summary: string }>;
  retryIntervalMs?: number;
}): Delivery {
  const { owner, engine, store, agentText, retryIntervalMs = DEFAULT_RETRY_INTERVAL_MS } = options;

  let isClosed = false;
  let isStarted = false;
  /** Undefined while sessions cannot be reached. */
  let transport: SessionTransport | undefined;

  const addressesUnderWay = new Set<Address>();
  const addressesToRepeat = new Set<Address>();

  let lastFirstCall: Promise<unknown> = Promise.resolve();
  /** First reaction calls that have not ended; each answers false when the pools closed before its turn. */
  const firstCalls = new Map<MessageId, Promise<boolean>>();
  let isRepeatingReactions = false;

  function ensureOpen(): void {
    if (isClosed) throw new EngineError("unavailable", "The message pools are closed, this call stored nothing");
  }

  /** Runs `access`, a single step on the store; throws `unavailable` when the pools are closed or the store's file fails. */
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

  function startReactionThenDelivery(message: PoolMessage): void {
    void callFirstReaction(message).then(() => attemptDelivery(message.to));
  }

  // Returns

  function sendBack(message: PoolMessage, inCharge: Address | null): void {
    if (message.kind === "returned") {
      store.drop(message.id);
      console.error(`Pool message ${message.original} is dropped: its recipient and its sender ${message.to} ended`);
      return;
    }
    const returned = store.returnToSender(message.id, inCharge);
    if (returned !== undefined) startReactionThenDelivery(returned);
  }

  /** Sends back what `address` can no longer receive and answers the rest, oldest first, without messages stored meanwhile. */
  async function deliverableMessages(address: Address): Promise<{ messages: PoolMessage[]; inTurnOnlyPools: Set<string> }> {
    const inbox = onOpenStore(() => store.undelivered(address));
    const pools = new Set(inbox.map((message) => message.pool));
    const inTurnOnlyPools = new Set<string>();
    for (const pool of pools) {
      const standing = await owner.standing(pool, address);
      ensureOpen();
      if (standing.state === "member") {
        if (standing.isReachedInTurnOnly === true) inTurnOnlyPools.add(pool);
        continue;
      }
      const inCharge = standing.state === "ended" ? standing.inCharge : null;
      for (const message of inbox) {
        if (message.pool === pool) onOpenStore(() => sendBack(message, inCharge));
      }
    }
    const inboxIds = new Set(inbox.map((message) => message.id));
    const messages = onOpenStore(() => store.undelivered(address)).filter((message) => inboxIds.has(message.id));
    return { messages, inTurnOnlyPools };
  }

  // Delivery

  /** A late return starts no turn: the work its sender wrote about is over, and many can come back at once. */
  function isLateReturn(message: PoolMessage): boolean {
    if (message.kind !== "returned") return false;
    const original = store.find(message.original);
    return original !== undefined && Date.parse(message.at) - Date.parse(original.at) > LATE_RETURN_MS;
  }

  /** Delivers to an engine session until its inbox is empty; offers any other session its oldest message. */
  async function deliverTo(address: Address): Promise<void> {
    while (true) {
      const { messages, inTurnOnlyPools } = await deliverableMessages(address);
      const [message] = messages;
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
      const isInTurnOnly = inTurnOnlyPools.has(message.pool);
      const { into } = await engine.injectContext(address, {
        ...content,
        outcome: "info",
        source: { kind: "toolServer", server: transport.serverName },
        react: !isInTurnOnly && !isLateReturn(message),
        key: message.id,
      });
      ensureOpen();
      if (isInTurnOnly && into === "idle") {
        const standing = await owner.standing(message.pool, address);
        onOpenStore(() => sendBack(message, standing.state === "ended" ? standing.inCharge : null));
        continue;
      }
      store.markDelivered(address, [message.id]);
    }
  }

  /** Never rejects. With an attempt under way, one more follows it. */
  async function attemptDelivery(address: Address): Promise<void> {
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

  function attemptAllDeliveries(): void {
    for (const address of store.addressesWithUndelivered()) void attemptDelivery(address);
  }

  async function repeatWhatFailed(): Promise<void> {
    try {
      attemptAllDeliveries();
      await repeatFailedReactions();
    } catch (error) {
      console.error("The message store could not be read, which is repeated:", error);
    }
  }

  for (const message of store.withoutReaction()) void callFirstReaction(message);
  const retryTimer = setInterval(() => void repeatWhatFailed(), retryIntervalMs);

  return {
    async post(draft) {
      const { message, isNew } = onOpenStore(() => store.append(draft));
      if (isNew) startReactionThenDelivery(message);
      const wasReactionCalled = await (firstCalls.get(message.id) ?? true);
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

    async history() {
      return onOpenStore(() => store.history());
    },

    async pending(post) {
      ensureOpen();
      return (await deliverableMessages(post)).messages;
    },

    isLateReturn: (message) => onOpenStore(() => isLateReturn(message)),

    async confirmPost(post, ids) {
      onOpenStore(() => store.markDelivered(post, ids));
    },

    standingChanged(address) {
      void attemptDelivery(address);
    },

    start(sessionTransport) {
      if (isStarted) throw new EngineError("invalid_input", "these message pools already belong to a tool server");
      isStarted = true;
      if (isClosed) return;
      transport = sessionTransport;
      attemptAllDeliveries();
    },

    streamOpened(session) {
      void attemptDelivery(session);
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
      void attemptDelivery(session);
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
