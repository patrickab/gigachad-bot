/**
 * Takeover of the messages that processes of an older release stored by plan name (`messages.send`): each one no
 * recipient got goes into its repository's message pool, once. Reads `<factoryHome>/messages/<encoded primary
 * checkout>.jsonl`, one append-only log per repository, and never writes there.
 * - Delete this module once no process of a release that has `messages.send` runs and `<factoryHome>/messages/` holds no
 *   message without a claim
 * - `message:<id>` in `notified.jsonl` is the delivery mark of the older release, here of the takeover too. It is set
 *   after the post: a crash between them posts again under the same derived id, which the pools store once. The id
 *   alone is not enough, as the pools forget a delivered message after some time
 * - A message to a plan goes to the session that supervises it now; it waits while a live plan has none, or while the
 *   repository has no brainstorm. One whose plan has ended is dropped with a log line
 * - An architect of that time has no seat in a pool: its message cannot come back to it, so its address is none the
 *   factory knows
 * Consumes the plans' supervisors (`plan/`) and the pool client. The tool server's look at waiting messages
 * (`actions/thread-supervisors.ts`) repeats it, so what an older process writes later is taken over too.
 */
import { readdir } from "node:fs/promises";
import { join } from "node:path";
import type { PostAddress } from "harness-bridge/message-pools";
import { Log, record, type Item } from "memory-store";
import { postMessage } from "../agents/message-client.ts";
import { derivedMessageId, poolName, postAddress } from "../agents/messages.ts";
import { factoryHome } from "../base/home.ts";
import { findBrainstorm, type Brainstorm } from "../plan/brainstorm.ts";
import { livePlans, supervisorOf } from "../plan/plan-supervisors.ts";
import { claimNotices, readDelivered } from "./notified.ts";

/** `plan`: a plan record's id. */
type OlderSender = { kind: "supervisor"; session: string; plan: string | null } | { kind: "architect"; plan: string } | { kind: "planner"; run: string };
type OlderMessage = { id: string; from: OlderSender; to: { kind: "plan"; plan: string } | { kind: "planner" }; text: string };

/** The plan records of a repository by id, and which of those that messages go to are live. */
type Plans = { records: ReadonlyMap<string, Item>; liveIds: ReadonlySet<string> };

const LOG_SUFFIX = ".jsonl";

const olderMessageRecord = record("plan-message", { describe: "a message to a plan's supervisor or to the planner", fields: {} });

const messagesDir = (): string => join(factoryHome(), "messages");

const deliveryKey = (message: OlderMessage): string => `message:${message.id}`;

/** The repositories an older release stored messages of. */
async function reposWithMessages(): Promise<string[]> {
  const files = await readdir(messagesDir()).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return [];
    throw error;
  });
  return files.filter((file) => file.endsWith(LOG_SUFFIX)).map((file) => decodeURIComponent(file.slice(0, -LOG_SUFFIX.length)));
}

/** Every message of the repository, oldest first. */
async function readMessages(repo: string): Promise<OlderMessage[]> {
  const log = new Log(olderMessageRecord, join(messagesDir(), `${encodeURIComponent(repo)}${LOG_SUFFIX}`), {});
  return (await log.since(0)).map(({ data }) => data as OlderMessage);
}

async function readPlans(brainstorm: Brainstorm, messages: readonly OlderMessage[]): Promise<Plans> {
  const plans: Item[] = await brainstorm.logs.plan.state();
  const recipientIds = new Set(messages.flatMap(({ to }) => (to.kind === "plan" ? [to.plan] : [])));
  const live = await livePlans(brainstorm, plans.filter((plan) => recipientIds.has(plan.id)));
  return { records: new Map(plans.map((plan) => [plan.id, plan])), liveIds: new Set(live.map((plan) => plan.id)) };
}

function senderAddress(repo: string, from: OlderSender): PostAddress {
  switch (from.kind) {
    case "planner":
      return postAddress({ role: "planner", repo });
    case "supervisor":
      return postAddress({ role: "supervisor", session: from.session });
    case "architect":
      return `post:architect/${from.plan}`;
  }
}

/** The text with the plan its sender spoke for: the pools name neither an architect nor a session whose plan has ended. */
function textWithSender({ from, text }: OlderMessage, { records }: Plans): string {
  if (from.kind === "planner" || from.plan === null) return text;
  const planName = String(records.get(from.plan)?.plan_name ?? from.plan);
  return `From the ${from.kind} of plan ${planName}:\n\n${text}`;
}

async function postToPool(repo: string, message: OlderMessage, to: PostAddress, plans: Plans): Promise<void> {
  await postMessage({
    id: derivedMessageId("older-plan-message", message.id),
    kind: "message",
    pool: poolName({ kind: "repository", repo }),
    from: senderAddress(repo, message.from),
    to,
    text: textWithSender(message, plans),
  });
}

/** Who gets the message now; `ended`: its plan has landed or was cancelled or removed; `unsupervised`: its live plan has no session yet. */
function recipientOf(repo: string, { to }: OlderMessage, { records, liveIds }: Plans): PostAddress | "ended" | "unsupervised" {
  if (to.kind === "planner") return postAddress({ role: "planner", repo });
  const plan = records.get(to.plan);
  if (plan === undefined || !liveIds.has(to.plan)) return "ended";
  const session = supervisorOf(plan);
  return session === undefined ? "unsupervised" : postAddress({ role: "supervisor", session });
}

async function takeOverMessage(repo: string, message: OlderMessage, plans: Plans): Promise<void> {
  const recipient = recipientOf(repo, message, plans);
  if (recipient === "unsupervised") return;
  if (recipient === "ended") console.error(`factory: dropped message ${message.id} of ${repo}: the plan it was sent to has ended`);
  else await postToPool(repo, message, recipient, plans);
  await claimNotices([{ key: deliveryKey(message) }]);
}

async function takeOverRepository(repo: string, delivered: ReadonlyMap<string, unknown>): Promise<void> {
  const undelivered = (await readMessages(repo)).filter((message) => !delivered.has(deliveryKey(message)));
  if (undelivered.length === 0) return;
  const brainstorm = findBrainstorm(repo);
  if (brainstorm === null) return;

  const plans = await readPlans(brainstorm, undelivered);
  // One after another: the pools keep the order in which they were sent.
  for (const message of undelivered) await takeOverMessage(repo, message, plans);
}

/** Posts what waits in the older files. A repository that fails goes to `onError`; its messages come with the next call. */
export async function takeOverOlderPlanMessages(onError: (error: unknown) => void): Promise<void> {
  try {
    const repos = await reposWithMessages();
    if (repos.length === 0) return;
    const delivered = await readDelivered();
    for (const repo of repos) await takeOverRepository(repo, delivered).catch(onError);
  } catch (error) {
    onError(error);
  }
}
