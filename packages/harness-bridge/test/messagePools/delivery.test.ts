// How the message pools move stored messages on a real store: to sessions, back to their senders, to the owner's
// reaction, and what their calls answer once closed.
import { afterEach, beforeEach, expect, setSystemTime, spyOn, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { InjectedContext, InjectResult, SessionId, TurnId } from "../../src/contract";
import { createDelivery, type Delivery } from "../../src/messagePools/delivery";
import type { OfferedMessage, SessionTransport } from "../../src/messagePools/sessionDelivery";
import { type MessageDraft, type MessageStore, openMessageStore, UnknownMessageError } from "../../src/messagePools/store";
import type { Address, MessageId, PoolMessage, PoolOwner, PostAddress, Standing } from "../../src/messagePools/types";
import { FakeEngine } from "../support/fakeEngine";

const ASKER = "asker" as SessionId;
const WORKER = "worker" as SessionId;
const OTHER = "other" as SessionId;
const LEAD: PostAddress = "post:lead";
const ENDED: Standing = { state: "ended", inCharge: LEAD };
const SHORT_RETRY_MS = 5;
/** Longer than any test: what happens did not need a repeat. */
const NO_RETRY_MS = 3_600_000;

/** Holds each injected key once per session, as the real one. */
class InjectingEngine extends FakeEngine {
  readonly calls: { session: SessionId; key: string }[] = [];
  /** Whether each call, in order, may start a turn. */
  readonly reacts: boolean[] = [];
  readonly conversations = new Map<SessionId, string[]>();
  failuresLeft = 0;
  /** Sessions that take the injection while its caller never hears of it. */
  readonly silentSessions = new Set<SessionId>();
  /** Sessions whose turn has ended: only an injection that may react starts one. */
  readonly idleSessions = new Set<SessionId>();
  callsUnderWay = 0;
  mostCallsUnderWay = 0;

  override injectContext = async (session: SessionId, input: InjectedContext): Promise<InjectResult> => {
    this.calls.push({ session, key: input.key! });
    this.reacts.push(input.react);
    if (this.failuresLeft > 0) {
      this.failuresLeft -= 1;
      throw new Error("engine down");
    }
    this.callsUnderWay += 1;
    this.mostCallsUnderWay = Math.max(this.mostCallsUnderWay, this.callsUnderWay);
    await Promise.resolve();
    const held = this.conversations.get(session) ?? [];
    const isHeld = held.includes(input.key!);
    if (!isHeld) this.conversations.set(session, [...held, input.key!]);
    if (this.silentSessions.has(session)) await new Promise(() => {});
    this.callsUnderWay -= 1;
    if (isHeld) return { into: "held" };
    if (this.idleSessions.has(session) && !input.react) return { into: "idle" };
    return { into: "started", turn: "turn" as TurnId };
  };
}

class FakeOwner implements PoolOwner {
  readonly standings = new Map<Address, Standing>();
  standingFailuresLeft = 0;
  react: (message: PoolMessage) => Promise<void> = async () => {};
  readonly reactions: string[] = [];

  seatsOf = async () => [];
  members = async () => [];
  standing = async (_pool: string, address: Address): Promise<Standing> => {
    if (this.standingFailuresLeft > 0) {
      this.standingFailuresLeft -= 1;
      throw new Error("owner cannot tell");
    }
    return this.standings.get(address) ?? { state: "member" };
  };
  onStored = async (message: PoolMessage): Promise<void> => {
    this.reactions.push(message.id);
    await this.react(message);
  };
}

class FakeTransport implements SessionTransport {
  readonly serverName = "tools";
  readonly outsideSessions = new Set<SessionId>();
  readonly offers: { session: SessionId; message: OfferedMessage }[] = [];

  isEngineSession(session: SessionId): boolean {
    return !this.outsideSessions.has(session);
  }

  offer(session: SessionId, message: OfferedMessage): void {
    this.offers.push({ session, message });
  }
}

let directory: string;
let store: MessageStore;
let engine: InjectingEngine;
let owner: FakeOwner;
let transport: FakeTransport;
let deliveries: Delivery[];
let errorLog: ReturnType<typeof spyOn>;

beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "pool-delivery-"));
  store = await openMessageStore(join(directory, "messages.sqlite"));
  engine = new InjectingEngine([]);
  owner = new FakeOwner();
  transport = new FakeTransport();
  deliveries = [];
  errorLog = spyOn(console, "error").mockImplementation(() => {});
});

afterEach(async () => {
  for (const delivery of deliveries) await delivery.close();
  store.close();
  errorLog.mockRestore();
  await rm(directory, { recursive: true, force: true });
  setSystemTime();
});

function open(retryIntervalMs = NO_RETRY_MS): Delivery {
  const delivery = createDelivery({
    owner,
    engine,
    store,
    agentText: async (message) => ({ text: message.text, summary: "a message" }),
    retryIntervalMs,
  });
  deliveries.push(delivery);
  return delivery;
}

function openStarted(retryIntervalMs?: number): Delivery {
  const delivery = open(retryIntervalMs);
  delivery.start(transport);
  return delivery;
}

function message(text: string, to: Address = WORKER): MessageDraft {
  return { kind: "message", pool: "crew", from: ASKER, to, text };
}

async function until(isReached: () => boolean): Promise<void> {
  while (!isReached()) await Bun.sleep(1);
}

const isInboxEmpty = (address: Address) => store.undelivered(address).length === 0;
const heldBy = (session: SessionId) => engine.conversations.get(session) ?? [];

test("an engine session gets its messages in the order stored, one at a time", async () => {
  const delivery = openStarted();
  const posted = await Promise.all(["one", "two", "three"].map((text) => delivery.post(message(text))));
  await until(() => isInboxEmpty(WORKER));

  expect(heldBy(WORKER)).toEqual(posted.map(({ id }) => id));
  expect(engine.mostCallsUnderWay).toBe(1);
});

test("an attempt that was cut off is repeated with the same key after a restart", async () => {
  engine.silentSessions.add(WORKER);
  const cutOff = openStarted();
  const { id } = await cutOff.post(message("one"));
  await until(() => heldBy(WORKER).length === 1);
  await cutOff.close();
  expect(isInboxEmpty(WORKER)).toBe(false);

  engine.silentSessions.clear();
  openStarted();
  await until(() => isInboxEmpty(WORKER));
  expect(engine.calls).toEqual([{ session: WORKER, key: id }, { session: WORKER, key: id }]);
  expect(heldBy(WORKER)).toEqual([id]);
});

test("a session whose attempt hangs holds back no other", async () => {
  engine.silentSessions.add(WORKER);
  const delivery = openStarted();
  await delivery.post(message("hangs"));
  await until(() => heldBy(WORKER).length === 1);

  await delivery.post(message("arrives", OTHER));
  await until(() => isInboxEmpty(OTHER));
  expect(isInboxEmpty(WORKER)).toBe(false);
});

test("an outside session gets the next message only after confirming the one before", async () => {
  transport.outsideSessions.add(WORKER);
  const delivery = openStarted(SHORT_RETRY_MS);
  const first = await delivery.post(message("one"));
  const second = await delivery.post(message("two"));
  const offeredIds = () => transport.offers.map((offer) => offer.message.id);
  await until(() => offeredIds().length >= 4);
  expect(new Set(offeredIds())).toEqual(new Set([first.id]));

  expect(delivery.confirm(WORKER, first.id)).toBe("recorded");
  await until(() => offeredIds().includes(second.id));
  expect(delivery.confirm(WORKER, first.id)).toBe("recorded");
  expect(engine.calls).toEqual([]);
});

test("an opened stream is offered the oldest message again", async () => {
  transport.outsideSessions.add(WORKER);
  const delivery = openStarted();
  const { id } = await delivery.post(message("one"));
  await until(() => transport.offers.length === 1);

  delivery.streamOpened(WORKER);
  await until(() => transport.offers.length === 2);
  expect(transport.offers[1]).toEqual({ session: WORKER, message: { id, text: "one", summary: "a message" } });
});

test("a session confirms neither another's message nor one of a post", async () => {
  const delivery = open();
  const toOther = await delivery.post(message("one", OTHER));
  const toPost = await delivery.post(message("two", LEAD));

  expect(delivery.confirm(WORKER, toOther.id)).toBe("unknown");
  expect(delivery.confirm(LEAD as unknown as SessionId, toPost.id)).toBe("unknown");
  expect(isInboxEmpty(LEAD)).toBe(false);
});

test.each<[string, Standing, Address | null]>([
  ["ended", ENDED, LEAD],
  ["unknown", { state: "unknown" }, null],
])("a message to an address that is %s goes back once", async (_state, standing, inCharge) => {
  owner.standings.set(WORKER, standing);
  const delivery = openStarted();
  const original = await delivery.post(message("one"));
  await until(() => heldBy(ASKER).length === 1);
  delivery.standingChanged(WORKER);
  await delivery.post(message("two", OTHER));
  await until(() => isInboxEmpty(OTHER));

  expect(heldBy(WORKER)).toEqual([]);
  expect(heldBy(ASKER)).toHaveLength(1);
  expect(store.find(heldBy(ASKER)[0]!)).toMatchObject({
    kind: "returned",
    from: WORKER,
    to: ASKER,
    text: "one",
    original: original.id,
    inCharge,
  });
});

test.each([
  { daysWaited: 0, startsTurn: true },
  { daysWaited: 2, startsTurn: false },
])("a message returned after $daysWaited days starts a turn in its sender: $startsTurn", async ({ daysWaited, startsTurn }) => {
  const stored = store.append(message("one")).message;
  setSystemTime(Date.parse(stored.at) + daysWaited * 24 * 60 * 60 * 1000);
  owner.standings.set(WORKER, ENDED);
  const delivery = openStarted();
  await until(() => heldBy(ASKER).length === 1);

  expect(engine.reacts).toEqual([startsTurn]);
  const returned = store.history().at(-1)!.message;
  expect([returned.kind, delivery.isLateReturn(returned)]).toEqual(["returned", !startsTurn]);
});

test("a session reached in its turn only starts none: what its ended turn did not read goes back", async () => {
  owner.standing = async (_pool, address) => (address === WORKER ? { state: "member", isReachedInTurnOnly: true } : { state: "member" });
  const delivery = openStarted();
  const read = await delivery.post(message("read"));
  await until(() => store.undelivered(WORKER).length === 0);
  engine.idleSessions.add(WORKER);
  const missed = await delivery.post(message("missed"));
  await until(() => heldBy(ASKER).length === 1);

  expect(engine.reacts.slice(0, 2)).toEqual([false, false]);
  const outcomes = new Map(store.history().map((record) => [record.message.id, record.outcome]));
  expect([outcomes.get(read.id), outcomes.get(missed.id)]).toEqual(["delivered", "returned"]);
});

test("only the messages of the pool in which the address ended go back", async () => {
  owner.standing = async (pool) => (pool === "crew" ? ENDED : { state: "member" });
  const delivery = open();
  await delivery.post(message("gone", LEAD));
  const kept = await delivery.post({ ...message("kept", LEAD), pool: "other crew" });

  expect(await delivery.pending(LEAD)).toEqual([kept]);
});

test("a message whose sender ended too is dropped, as a returned one never goes back", async () => {
  owner.standings.set(WORKER, ENDED).set(ASKER, ENDED);
  const delivery = openStarted();
  await delivery.post(message("one"));
  await until(() => owner.reactions.length === 2 && store.addressesWithUndelivered().length === 0);

  const returned = store.find(owner.reactions[1]!)!;
  expect(returned.kind).toBe("returned");
  expect(engine.calls).toEqual([]);
  await delivery.post(message("two", OTHER));
  expect(owner.reactions).toHaveLength(3);
});

test("a rejecting standing keeps the message and is asked again", async () => {
  owner.standingFailuresLeft = 2;
  const delivery = openStarted(SHORT_RETRY_MS);
  const { id } = await delivery.post(message("one"));
  await until(() => isInboxEmpty(WORKER));

  expect(owner.standingFailuresLeft).toBe(0);
  expect(heldBy(WORKER)).toEqual([id]);
});

test("a rejecting engine keeps the message and is called again with the same key", async () => {
  engine.failuresLeft = 2;
  const delivery = openStarted(SHORT_RETRY_MS);
  const { id } = await delivery.post(message("one"));
  await until(() => isInboxEmpty(WORKER));

  expect(engine.calls.map(({ key }) => key)).toEqual([id, id, id]);
  expect(heldBy(WORKER)).toEqual([id]);
});

test("a post's messages stay pending, oldest first, until the owner confirms them", async () => {
  const delivery = openStarted();
  const first = await delivery.post(message("one", LEAD));
  const second = await delivery.post(message("two", LEAD));
  expect(await delivery.pending(LEAD)).toEqual([first, second]);

  await delivery.confirmPost(LEAD, [first.id]);
  await delivery.confirmPost(LEAD, [first.id]);
  expect(await delivery.pending(LEAD)).toEqual([second]);
  expect(engine.calls).toEqual([]);
  expect(transport.offers).toEqual([]);
});

test("confirming a foreign id rejects and records nothing", async () => {
  const delivery = open();
  const own = await delivery.post(message("one", LEAD));
  const foreign = await delivery.post(message("two", "post:other"));

  await expect(delivery.confirmPost(LEAD, [own.id, foreign.id])).rejects.toBeInstanceOf(UnknownMessageError);
  expect(await delivery.pending(LEAD)).toEqual([own]);
});

test("pending rejects while the owner cannot tell the standing", async () => {
  const delivery = open();
  const stored = await delivery.post(message("one", LEAD));
  owner.standingFailuresLeft = 1;

  await expect(delivery.pending(LEAD)).rejects.toThrow("owner cannot tell");
  expect(await delivery.pending(LEAD)).toEqual([stored]);
});

test("messages to an ended post go back although nobody fetches them", async () => {
  const delivery = openStarted(SHORT_RETRY_MS);
  await delivery.post(message("one", LEAD));
  owner.standings.set(LEAD, ENDED);
  await until(() => heldBy(ASKER).length === 1);

  expect(isInboxEmpty(LEAD)).toBe(true);
});

test("post resolves after the reaction, and reactions are called one after another in the order stored", async () => {
  const steps: string[] = [];
  owner.react = async ({ text }) => {
    steps.push(`${text} begins`);
    await Bun.sleep(1);
    steps.push(`${text} ends`);
  };
  const delivery = open();
  const post = async (text: string) => {
    await delivery.post(message(text));
    steps.push(`${text} posted`);
  };
  await Promise.all([post("one"), post("two")]);

  expect(steps.filter((step) => !step.endsWith("posted"))).toEqual(["one begins", "one ends", "two begins", "two ends"]);
  expect(steps.indexOf("one posted")).toBeGreaterThan(steps.indexOf("one ends"));
  expect(steps.at(-1)).toBe("two posted");
});

test("a rejected reaction does not fail the sender and is called again until it resolves", async () => {
  let failuresLeft = 2;
  owner.react = async () => {
    if (failuresLeft-- > 0) throw new Error("cannot pause");
  };
  const delivery = open(SHORT_RETRY_MS);
  const { id } = await delivery.post(message("one"));
  await until(() => store.withoutReaction().length === 0);

  expect(owner.reactions).toEqual([id, id, id]);
});

test("a reaction left open by an earlier run is called before those of new messages", async () => {
  owner.react = async () => {
    throw new Error("cannot pause");
  };
  const earlier = open();
  const left = await earlier.post(message("left"));
  await earlier.close();

  owner.react = async () => {};
  const added = await open().post(message("added"));
  expect(owner.reactions).toEqual([left.id, left.id, added.id]);
});

test("a returned message has a reaction too", async () => {
  owner.standings.set(WORKER, ENDED);
  const original = await openStarted().post(message("one"));
  await until(() => heldBy(ASKER).length === 1);

  expect(owner.reactions).toEqual([original.id, heldBy(ASKER)[0]!]);
});

test("a reaction may fetch what is pending, also when that sends messages back", async () => {
  const delivery = open();
  const fetched: PoolMessage[][] = [];
  owner.react = async ({ to }) => {
    if (to === LEAD) fetched.push(await delivery.pending(LEAD));
  };
  const first = await delivery.post(message("one", LEAD));
  owner.standings.set(LEAD, ENDED);
  await delivery.post(message("two", LEAD));

  expect(fetched).toEqual([[first], []]);
  await until(() => owner.reactions.length === 4);
  expect(store.undelivered(ASKER).map(({ text }) => text)).toEqual(["one", "two"]);
});

test("after stop nothing reaches a session, while posts still work", async () => {
  const delivery = openStarted();
  delivery.stop();
  await delivery.post(message("one"));
  const toPost = await delivery.post(message("two", LEAD));

  expect(await delivery.pending(LEAD)).toEqual([toPost]);
  expect(engine.calls).toEqual([]);
  expect(isInboxEmpty(WORKER)).toBe(false);
});

test("after close every call on the store rejects and the inbox stays", async () => {
  const delivery = openStarted();
  const { id } = await delivery.post(message("one", LEAD));
  await delivery.close();
  await delivery.close();
  delivery.stop();

  await expect(delivery.post(message("two"))).rejects.toMatchObject({ code: "unavailable" });
  await expect(delivery.pending(LEAD)).rejects.toMatchObject({ code: "unavailable" });
  await expect(delivery.openQuestions(LEAD)).rejects.toMatchObject({ code: "unavailable" });
  await expect(delivery.pendingPosts()).rejects.toMatchObject({ code: "unavailable" });
  await expect(delivery.confirmPost(LEAD, [id as MessageId])).rejects.toMatchObject({ code: "unavailable" });
  expect(() => delivery.confirm(WORKER, id)).toThrow("closed");
  expect(store.undelivered(LEAD).map((left) => left.id)).toEqual([id]);
});
