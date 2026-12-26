/**
 * The pool messages waiting for supervisors (contract pool-inboxes, "Supervisor"): which session gets those of a post
 * now, and who delivers each one, so that several looking processes deliver it once and none loses it.
 * - `message-claims.jsonl` holds one claim per message under way: its id and post, never its text, which has its one
 *   home in the pools, and the session it goes to
 * - A claim names the notifier that delivers and its long-lived process. It is void once that process is dead, and for
 *   the notifier itself, whose looks never overlap: an own claim it still finds is one whose look failed
 * - `isBeingDeliveredTo` tells whether a live process is delivering any message to a session: such a process claims no
 *   further one meanwhile, so what waits unclaimed is still its to deliver
 * - A delivery is recorded in the claim first and confirmed in the pool after it. A message that still waits although
 *   its claim says delivered is only confirmed
 * - Not for functions of a kind of pool: `waitingPosts` asks the holder of the messages
 * Consumes `agents/message-client.ts` and `supervisorIn`. Provides the notifier's look (`notice-look.ts`), the actions
 * `notices.*` and the tool server's delivery (`actions/thread-supervisors.ts`).
 */
import { join } from "node:path";
import type { MessageId, PostAddress } from "harness-bridge/message-pools";
import { boolean, line, Log, number, record, type Item } from "memory-store";
import { confirmMessages, pendingMessages, pendingPosts } from "../agents/message-client.ts";
import type { PendingMessage } from "../agents/message-host.ts";
import { parsePost, type PostRef } from "../agents/messages.ts";
import { factoryHome } from "../base/home.ts";
import { procAlive, procStart } from "../base/lock.ts";
import { FactoryError, writeAtomic } from "../base/util.ts";
import { supervisorIn } from "../plan/message-kinds.ts";

/** A notifier and the process it runs in, never the CLI child that looks for it. */
export type Deliverer = { notifier: string; pid: number };

/** A message its claimer is to deliver; `claim` is given back by `recordDeliveredMessages` or `releaseMessages`. */
export type ClaimedMessage = PendingMessage & { claim: string };

type SupervisorPost = Extract<PostRef, { role: "supervisor" }>;
type WaitingPost = { address: PostAddress; post: PostRef };

const BY = "factory";

const messageClaim = record("message_claim", {
  describe: "who delivers a pool message to its supervisor",
  fields: {
    message: line({ required: true }),
    post: line({ required: true }),
    session: line({ required: true }),
    notifier: line({ required: true }),
    pid: number(),
    processStart: line({ required: true }),
    isDelivered: boolean(),
  },
});

type MessageClaim = Item<typeof messageClaim.fields>;

const claimsLog = () => new Log(messageClaim, join(factoryHome(), "message-claims.jsonl"), {});

/** Whether the claim still holds its message back from others: it is under way while the claiming process lives. */
const isLiveClaim = async ({ isDelivered, pid, processStart }: MessageClaim): Promise<boolean> => !isDelivered && procAlive(pid, processStart);

/** Whether a live process is delivering a message to `session`, from whichever post. */
export async function isBeingDeliveredTo(session: string): Promise<boolean> {
  const claims = await claimsLog().query((claim) => claim.session === session);
  return (await Promise.all(claims.map(isLiveClaim))).includes(true);
}

/** Holds a marker file per session a message arrived for, rewritten at each and watched by the session's notifiers. */
export function messageMarksDir(): string {
  return join(factoryHome(), "message-marks");
}

/** The name of the session's marker in `messageMarksDir`. */
export const messageMark = (session: string): string => `${session}.changed`;

/** Has the open notifiers of `session` look now. A hint: a repeated look finds the same messages without it. */
export async function markMessageFor(session: string): Promise<void> {
  await writeAtomic(join(messageMarksDir(), messageMark(session)), new Date().toISOString());
}

/** The posts of known form with undelivered messages. */
export async function waitingPosts(): Promise<WaitingPost[]> {
  return (await pendingPosts()).flatMap((address) => {
    const post = parsePost(address);
    return post === null ? [] : [{ address, post }];
  });
}

/** The session that gets the messages of a supervisor's post now; null: nobody supervises there. */
export async function sessionOfPost(post: SupervisorPost): Promise<string | null> {
  return "session" in post ? post.session : supervisorIn(post.pool);
}

/**
 * Claims the messages waiting for `session`, oldest first. A post whose supervisor cannot be found out costs the others
 * nothing: its messages stay due, and the tool server's look says why.
 */
export async function claimMessages(session: string, { notifier, pid }: Deliverer): Promise<ClaimedMessage[]> {
  const waiting = await messagesFor(session);
  if (waiting.length === 0) return [];
  const processStart = await procStart(pid);
  if (processStart === null) throw new FactoryError("failed", `process ${pid}, which is to deliver messages, does not run`);

  let claimable: PendingMessage[] = [];
  let delivered: PendingMessage[] = [];
  const written = await claimsLog().appendWith(async ({ items }) => {
    const claims = Map.groupBy(items, (item) => item.message);
    const claimsOf = ({ message }: PendingMessage) => claims.get(message.id) ?? [];
    const isUnderWay = async (pending: PendingMessage): Promise<boolean> => {
      const areHeld = claimsOf(pending).map((claim) => claim.notifier !== notifier && isLiveClaim(claim));
      return (await Promise.all(areHeld)).includes(true);
    };
    delivered = waiting.filter((pending) => claimsOf(pending).some((claim) => claim.isDelivered));
    const undelivered = waiting.filter((pending) => !delivered.includes(pending));
    const areUnderWay = await Promise.all(undelivered.map(isUnderWay));
    claimable = undelivered.filter((_, index) => !areUnderWay[index]);

    const voidClaims = claimable.flatMap(claimsOf);
    return [
      ...voidClaims.map(({ id }) => ({ op: "remove" as const, id, reason: "its deliverer ended" })),
      ...claimable.map(({ message }) => ({ op: "add" as const, data: { message: message.id, post: message.to, session, notifier, pid, processStart, isDelivered: false } })),
    ];
  }, BY);
  await confirm(delivered.map(({ message }) => ({ message: message.id, post: message.to })));

  const claimIds = (written ?? []).filter(({ op }) => op === "add").map(({ id }) => id as string);
  return claimable.map((pending, index) => ({ ...pending, claim: claimIds[index] }));
}

async function messagesFor(session: string): Promise<PendingMessage[]> {
  const inboxes = (await waitingPosts()).map(async ({ address, post }) => {
    if (post.role !== "supervisor") return [];
    const receiver = await sessionOfPost(post).catch(() => null);
    return receiver === session ? pendingMessages(address) : [];
  });
  const waiting = (await Promise.all(inboxes)).flat();
  return waiting.sort((a, b) => a.message.at.localeCompare(b.message.at));
}

/** Records that the messages of `claims` reached their session, then confirms them. */
export async function recordDeliveredMessages(claims: readonly string[]): Promise<void> {
  const claimIds = new Set(claims);
  let delivered: { message: string; post: string }[] = [];
  await claimsLog().appendWith(({ items }) => {
    const claimed = items.filter(({ id }) => claimIds.has(id));
    delivered = claimed;
    return claimed.filter((claim) => !claim.isDelivered).map(({ id }) => ({ op: "edit" as const, id, data: { isDelivered: true } }));
  }, BY);
  await confirm(delivered);
}

/** Confirms messages whose delivery is recorded. Never rejects: while the holder cannot be reached the next look repeats it. */
async function confirm(messages: readonly { message: string; post: string }[]): Promise<void> {
  const byPost = Map.groupBy(messages, ({ post }) => post as PostAddress);
  const confirmations = [...byPost].map(([post, delivered]) => confirmMessages(post, delivered.map(({ message }) => message as MessageId)));
  await Promise.allSettled(confirmations);
}

/** Gives back the claims of messages that reached nobody: any look may claim them again. */
export async function releaseMessages(claims: readonly string[]): Promise<void> {
  const claimIds = new Set(claims);
  await claimsLog().appendWith(
    ({ items }) => items.filter(({ id, isDelivered }) => claimIds.has(id) && !isDelivered).map(({ id }) => ({ op: "remove" as const, id, reason: "not delivered" })),
    BY,
  );
}
