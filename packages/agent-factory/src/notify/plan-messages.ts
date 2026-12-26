/**
 * Durable messages to the supervisor of a plan and to a repository's planner (contract plan-messages): what is stored,
 * whom a name means, which messages are due to which session, and the planner's inbox. The only module that knows
 * the files `<factoryHome>/messages/<encoded primary checkout>.jsonl`, one append-only `Log` per repository.
 * - A delivery is the claim of `planMessageKey(id)` in `notified.jsonl` (`notified.ts`); the log of messages stores none
 * - A message to a plan names the plan record, never a session: its supervisor is looked up when it is delivered
 * - A live plan is one whose standing (`plan/plan-standing.ts`) is neither landed nor cancelled; that, and which
 *   session supervises a plan, are decided here only
 * - Message ids are unique across repositories, as all of them share the delivery keys
 * Consumes the brainstorm and plan standings (`plan/`); has the tool server run after a send so that it delivers.
 */
import { randomUUID } from "node:crypto";
import { readdir } from "node:fs/promises";
import { join } from "node:path";
import { Log, record, type Item } from "memory-store";
import { ensureToolServer } from "../agents/tool-server.ts";
import { factoryHome } from "../base/home.ts";
import { errorText, FactoryError } from "../base/util.ts";
import type { BrainstormLook } from "../answers.ts";
import { findBrainstorm, lookBrainstorm, sessionsOf, type Brainstorm } from "../plan/brainstorm.ts";
import { planStandings, planStoreWaves } from "../plan/plan-standing.ts";
import { claimNotices, readDelivered, type Sending } from "./notified.ts";

/** Who can be addressed; `plan`: a plan record's id. */
export type MessageRecipient = { kind: "plan"; plan: string } | { kind: "planner" };
/** Who can send. */
export type MessageSenderParty =
  | { kind: "supervisor"; session: string; plan: string | null }
  | { kind: "architect"; plan: string }
  | { kind: "planner"; run: string };
export type PlanMessage = {
  id: string;
  at: string;
  from: MessageSenderParty;
  to: MessageRecipient;
  text: string;
  /** When it reached its recipient; null before. */
  deliveredAt: string | null;
};

/** An undelivered message to a plan with what its delivery needs. */
export type DuePlanMessage = {
  message: PlanMessage;
  /** The primary checkout of the repository whose brainstorm the message is about. */
  repo: string;
  /** The session that supervises the plan now. */
  session: string;
  /** Who sent it, for people and agents. */
  senderName: string;
  /** What `messages.send` takes as `to` for the answer; null: nobody can be answered. */
  answerTo: string | null;
};

type StoredMessage = Omit<PlanMessage, "deliveredAt">;

/** A repository's plan records by id, and which of them are live. */
type Plans = { records: Map<string, Item>; liveIds: Set<string> };

const BY = "factory";

const messageRecord = record("plan-message", { describe: "a message to a plan's supervisor or to the planner", fields: {} });

export function messagesDir(): string {
  return join(factoryHome(), "messages");
}

const messagesLog = (repo: string) => new Log(messageRecord, join(messagesDir(), `${encodeURIComponent(repo)}.jsonl`), {});

/** The notice key of a message, the one key of its delivery. */
export function planMessageKey(id: string): string {
  return `message:${id}`;
}

async function readStoredMessages(repo: string): Promise<StoredMessage[]> {
  const actions = await messagesLog(repo).since(0);
  return actions.map(({ at, data }) => ({ ...(data as Omit<StoredMessage, "at">), at }));
}

function withDelivery(message: StoredMessage, delivered: ReadonlyMap<string, Sending>): PlanMessage {
  const sending = delivered.get(planMessageKey(message.id));
  return { ...message, deliveredAt: sending === undefined ? null : new Date(sending.first).toISOString() };
}

/** Every message of the repository, oldest first. */
export async function readPlanMessages(repo: string): Promise<PlanMessage[]> {
  const [messages, delivered] = await Promise.all([readStoredMessages(repo), readDelivered()]);
  return messages.map((message) => withDelivery(message, delivered));
}

/** The ids of the brainstorm's plans that are neither landed nor cancelled. */
async function livePlanIds(brainstorm: Brainstorm, look: BrainstormLook): Promise<Set<string>> {
  const standings = await planStandings(brainstorm, look, await planStoreWaves(look));
  const isLive = (id: string) => !["done", "cancelled"].includes(standings.get(id)!.state);
  return new Set(look.logs.plan.items.map(({ id }) => id).filter(isLive));
}

/** The plans of the repository's brainstorm; null without a brainstorm. */
async function findPlans(repo: string): Promise<Plans | null> {
  const brainstorm = findBrainstorm(repo);
  if (brainstorm === null) return null;
  const look = await lookBrainstorm(brainstorm);
  const records = new Map(look.logs.plan.items.map((item) => [item.id, item as Item]));
  return { records, liveIds: await livePlanIds(brainstorm, look) };
}

async function requirePlans(repo: string): Promise<Plans> {
  const plans = await findPlans(repo);
  if (plans === null) throw new FactoryError("not_found", `${repo} has no brainstorm store`);
  return plans;
}

const planName = (plan: Item): string => String(plan.plan_name);

/** The session that supervises the plan: the one the factory starts it as. */
const supervisorOf = (plan: Item): string | undefined => sessionsOf(plan)[0];

/** The ids of the plans `session` supervises, in the order they were added. */
export async function supervisedPlanIds(brainstorm: Brainstorm, session: string): Promise<string[]> {
  const plans = await brainstorm.logs.plan.state();
  return plans.filter((plan) => supervisorOf(plan) === session).map((plan) => plan.id);
}

/** The last of `planIds` that is live; null when none is. Judges no plan for an empty list. */
export async function newestLivePlanId(brainstorm: Brainstorm, planIds: readonly string[]): Promise<string | null> {
  if (planIds.length === 0) return null;
  const liveIds = await livePlanIds(brainstorm, await lookBrainstorm(brainstorm));
  return planIds.findLast((id) => liveIds.has(id)) ?? null;
}

const liveIdsNamed = ({ records, liveIds }: Plans, name: string): string[] => [...liveIds].filter((id) => planName(records.get(id)!) === name);

/** The live plan record of `id`; rejects an unknown, landed or cancelled one. */
function requireLivePlan({ records, liveIds }: Plans, id: string): Item {
  const plan = records.get(id);
  if (plan === undefined) throw new FactoryError("not_found", `no plan ${id}`);
  if (!liveIds.has(id)) throw new FactoryError("refused", `plan ${id} (${planName(plan)}) has landed or was cancelled`);
  return plan;
}

/** The recipient `to` names in the repository's brainstorm: `planner`, a plan record's id or the name of a live plan. */
export async function resolveRecipient(repo: string, to: string): Promise<MessageRecipient> {
  const plans = await requirePlans(repo);
  if (to === "planner") return { kind: "planner" };
  if (plans.records.has(to)) return { kind: "plan", plan: requireLivePlan(plans, to).id };

  const [id, ...otherIds] = liveIdsNamed(plans, to);
  if (otherIds.length > 0) throw new FactoryError("refused", `several live plans are named ${to}: ${[id, ...otherIds].join(", ")}; name one by its id`);
  if (id !== undefined) return { kind: "plan", plan: id };

  const endedPlan = [...plans.records.values()].find((plan) => planName(plan) === to);
  if (endedPlan !== undefined) requireLivePlan(plans, endedPlan.id);
  throw new FactoryError("not_found", `no plan ${to}`);
}

/** Rejects a message to a plan that could not be delivered, or that would come back to its sender. */
function requireReachableSupervisor(plans: Plans, id: string, from: MessageSenderParty): void {
  const session = supervisorOf(requireLivePlan(plans, id));
  if (session === undefined) throw new FactoryError("refused", `no session supervises plan ${id}`);
  const isOwnPlan = from.kind === "supervisor" && from.session === session;
  if (isOwnPlan) throw new FactoryError("refused", `you supervise plan ${id} yourself`);
}

/** Stores a message of the brainstorm of the primary checkout `repo`; after an error nothing is stored. */
export async function sendPlanMessage(message: { repo: string; from: MessageSenderParty; to: MessageRecipient; text: string }): Promise<{ id: string }> {
  const { repo, from, to, text } = message;
  if (text.trim() === "") throw new FactoryError("invalid", "the text of a message must not be blank");
  const plans = await requirePlans(repo);
  if (to.kind === "plan") requireReachableSupervisor(plans, to.plan, from);

  const id = randomUUID();
  await messagesLog(repo).event({ id, from, to, text }, BY);
  // The message is stored for good: a server that cannot start delivers it once a later start succeeds.
  await ensureToolServer().catch((error: unknown) => console.error(`factory: no tool server to deliver message ${id}: ${errorText(error)}`));
  return { id };
}

/** The sender's name and what answers it. */
function describeSender(from: MessageSenderParty, plans: Plans): Pick<DuePlanMessage, "senderName" | "answerTo"> {
  if (from.kind === "planner") return { senderName: "the planner", answerTo: "planner" };

  const plan = from.plan === null ? undefined : plans.records.get(from.plan);
  if (plan === undefined) {
    const senderName = from.kind === "architect" ? `the architect of plan ${from.plan}` : "a supervisor session";
    return { senderName, answerTo: null };
  }
  const name = planName(plan);
  const senderName = `the ${from.kind} of plan ${name}`;
  const isAnswerable = plans.liveIds.has(plan.id) && supervisorOf(plan) !== undefined;
  if (!isAnswerable) return { senderName, answerTo: null };
  // `planner` always means the planner, so a plan of that name is answered by its id.
  const isNameUnique = name !== "planner" && liveIdsNamed(plans, name).length === 1;
  return { senderName, answerTo: isNameUnique ? name : plan.id };
}

async function duePlanMessagesOf(repo: string, delivered: ReadonlyMap<string, Sending>): Promise<DuePlanMessage[]> {
  const undelivered = (await readStoredMessages(repo)).filter(
    (message) => message.to.kind === "plan" && !delivered.has(planMessageKey(message.id)),
  );
  if (undelivered.length === 0) return [];
  const plans = await findPlans(repo);
  if (plans === null) return [];

  return undelivered.flatMap((message) => {
    const recipient = plans.records.get((message.to as { plan: string }).plan);
    const session = recipient && supervisorOf(recipient);
    if (session === undefined) return [];
    return [{ message: withDelivery(message, delivered), repo, session, ...describeSender(message.from, plans) }];
  });
}

/** The repositories that have messages. */
async function messageRepos(): Promise<string[]> {
  const files = await readdir(messagesDir()).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return [];
    throw error;
  });
  return files.filter((file) => file.endsWith(".jsonl")).map((file) => decodeURIComponent(file.slice(0, -".jsonl".length)));
}

/**
 * The messages to plans of every repository whose key is not in `delivered`, oldest first. A repository that cannot be
 * read goes to `onError` and its messages stay due; an `onError` that throws fails the call.
 */
export async function duePlanMessages(delivered: ReadonlyMap<string, Sending>, onError: (error: unknown) => void): Promise<DuePlanMessage[]> {
  const repos = await messageRepos();
  const dueOf = (repo: string) =>
    duePlanMessagesOf(repo, delivered).catch((error: unknown) => {
      onError(error);
      return [];
    });
  const due = await Promise.all(repos.map(dueOf));
  return due.flat().sort((first, second) => first.message.at.localeCompare(second.message.at));
}

/** The planner's messages not delivered yet, oldest first. Changes nothing. */
export async function plannerInbox(repo: string): Promise<PlanMessage[]> {
  const messages = await readPlanMessages(repo);
  return messages.filter((message) => message.to.kind === "planner" && message.deliveredAt === null);
}

/** Marks the planner's messages `ids` as delivered; ids delivered already are skipped. */
export async function takePlannerMessages(repo: string, ids: readonly string[]): Promise<void> {
  const named = new Set(ids);
  const taken = (await plannerInbox(repo)).filter((message) => named.has(message.id));
  await claimNotices(taken.map((message) => ({ key: planMessageKey(message.id) })));
}
