// Pending messages on the t3 fork (`pendingMessages`): the steer and follow-up messages the harness has not read.
// - Rejects `unsupported` (capability `queue`) only when the session's harness declares neither `steer` nor `queue`
// - Two fork records make the list (`pendingMessagesOf`, the one rule the operation and `events.ts` share):
//   - a follow-up is a run waiting in the queue (`queued`, not held): its text is the user message its
//     `userMessageId` names, its time the run's `requestedAt`. A steer the fork parked as a queued run
//     (`steerWhenReadyRunId`) is listed as a steer. A held run never starts for this engine (see `mapping.ts`)
//   - a steer is a `user_message` turn item of a steer intent while it is `pending`: the provider marks it so until
//     the harness reads it (`completed`) or an interrupt drops it (`cancelled`)
// - An injected context (`injectedContext.ts`) is never listed, neither as a queued run the fork parked it as nor as
//   an unread steer: its message text is recognised by its wrapping
// - A message's id is the fork's message id; the list is oldest first. A queued run whose message text is not known
//   yet is left out: its `message.updated` follows its `run.created`, and listing it textless would announce twice
// - The event stream keeps, as its own state, the texts of the queued runs' messages and the unread steer items
//   (`trackQueuedMessage`, `forgetDequeuedMessage`, `trackSteerItem`); both are JSON-safe for its cursor
// - Declares no capability: it rides on `steer` / `queue` of `turnControl.ts`
// Works with `engine.ts` (delegates here), `events.ts` (`pending.updated`), `mapping.ts` (held runs, context
// references), `transcriptItems.ts` (the turn item's fields) and `injectedContext.ts` (recognising injections).
import type { Capability, HarnessId, PendingMessage, SessionId } from "harness-bridge";

import { translatingWireErrors, unsupported } from "./errors";
import { injectedContextOf } from "./injectedContext";
import { isRunHeld, withoutContextReferences } from "./mapping";
import type { T3TurnItem } from "./transcriptItems";
import type { HarnessCapabilities } from "./turnControl";
import type { Wire } from "./wire";
import type { T3Run, T3Thread } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set();

const STEER_INPUT_INTENTS: ReadonlySet<string> = new Set(["steer", "promoted_queued_to_steer"]);

/** A run with the fields of its place in the queue. */
type T3QueueRun = T3Run & { requestedAt: string; steerWhenReadyRunId?: string };

/** The fork's `message.updated` payload, as far as a follow-up's text is read. */
export type T3ConversationMessage = { id: string; role: string; text: string };

type T3UserMessageItem = T3TurnItem & { type: "user_message"; messageId: string; inputIntent: string; text: string };

/** What the list derives from: the session's runs, the user messages' texts by id and its turn items. */
export type PendingSources = {
  runs: Iterable<T3Run>;
  /** At least the texts of the queued runs' messages. */
  messageTexts: ReadonlyMap<string, string>;
  /** Items other than unread steers are ignored. */
  turnItems: Iterable<T3TurnItem>;
};

type PendingProjection = { thread: T3Thread; runs: T3Run[]; messages: T3ConversationMessage[]; turnItems: T3TurnItem[] };

export async function pendingMessages(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
): Promise<PendingMessage[]> {
  const projection = await translatingWireErrors(
    wire.call<PendingProjection>("orchestration.getThreadProjection", {
      threadId: id,
      fields: ["runs", "messages", "turnItems"],
    }),
  );
  const capabilities = capabilitiesOf(projection.thread.providerInstanceId as HarnessId);
  const hasPendingDelivery = capabilities.has("steer") || capabilities.has("queue");
  if (!hasPendingDelivery) throw unsupported("queue", 'requires capability "steer" or "queue"');
  const messageTexts = new Map(projection.messages.map((message) => [message.id, message.text]));
  return pendingMessagesOf({ runs: projection.runs, messageTexts, turnItems: projection.turnItems });
}

/** The unread steer and follow-up messages, oldest first. */
export function pendingMessagesOf({ runs, messageTexts, turnItems }: PendingSources): PendingMessage[] {
  const followUps = [...runs].filter(isWaitingInQueue).flatMap((run): PendingMessage[] => {
    const text = messageTexts.get(run.userMessageId);
    if (text === undefined || isInjection(text)) return [];
    const delivery = run.steerWhenReadyRunId === undefined ? "queue" : "steer";
    return [{ id: run.userMessageId, delivery, text: withoutContextReferences(text), at: run.requestedAt }];
  });
  const steers = [...turnItems].filter(isUnreadUserSteer).map(
    (item): PendingMessage => ({
      id: item.messageId,
      delivery: "steer",
      text: withoutContextReferences(item.text),
      at: item.startedAt ?? item.updatedAt,
    }),
  );
  return [...followUps, ...steers].sort((first, second) => Date.parse(first.at) - Date.parse(second.at));
}

export function isSamePendingList(first: PendingMessage[], second: PendingMessage[]): boolean {
  return JSON.stringify(first) === JSON.stringify(second);
}

/** Keeps the message's text when it is the message of a queued run in `runs`. */
export function trackQueuedMessage(
  messageTexts: Map<string, string>,
  runs: Iterable<T3Run>,
  message: T3ConversationMessage,
): void {
  const isQueuedRunMessage = [...runs].some((run) => run.userMessageId === message.id && run.status === "queued");
  if (message.role === "user" && isQueuedRunMessage) messageTexts.set(message.id, message.text);
}

/** Drops the run's message text once the run has left the queue. */
export function forgetDequeuedMessage(messageTexts: Map<string, string>, run: T3Run): void {
  if (run.status !== "queued") messageTexts.delete(run.userMessageId);
}

/** Keeps `item` in `unreadSteers` (by item id) while it is an unread steer, drops it otherwise. */
export function trackSteerItem(unreadSteers: Map<string, T3TurnItem>, item: T3TurnItem): void {
  if (isUnreadSteer(item)) unreadSteers.set(item.id, item);
  else unreadSteers.delete(item.id);
}

/** The texts of the queued runs' messages among `messages`, by message id. */
export function queuedMessageTexts(runs: T3Run[], messages: T3ConversationMessage[]): Map<string, string> {
  const messageTexts = new Map<string, string>();
  for (const message of messages) trackQueuedMessage(messageTexts, runs, message);
  return messageTexts;
}

/** An injected context (`injectedContext.ts`) travels as a message but is never a pending one. */
function isInjection(messageText: string): boolean {
  return injectedContextOf(messageText) !== undefined;
}

function isWaitingInQueue(run: T3Run): run is T3QueueRun {
  return run.status === "queued" && !isRunHeld(run);
}

function isUnreadUserSteer(item: T3TurnItem): item is T3UserMessageItem {
  return isUnreadSteer(item) && !isInjection(item.text);
}

function isUnreadSteer(item: T3TurnItem): item is T3UserMessageItem {
  if (item.type !== "user_message" || item.status !== "pending") return false;
  return STEER_INPUT_INTENTS.has((item as T3UserMessageItem).inputIntent);
}
