/**
 * The messages namespace (contract plan-messages): `messages.send` to the supervisor of a plan or to the planner, and
 * `messages.list` of the caller's own messages, over the store `notify/plan-messages.ts`.
 * - Who calls is said by `calling-agent.ts`: a supervisor, an architect or the planner has messages, no orchestrator
 * - Nobody writes to an architect, so it only finds what it sent. The planner finds what any of its runs sent or got
 * - The agent's text of `messages.list` is not scrubbed (`factory-tool.ts`), so its view scrubs all but the messages
 *   and their ids, by which the notice of a long message (`notify/notify.ts`) names it
 */
import { opt, str } from "harness-bridge/schema";
import { action, namespace, REPO, type ActionContext } from "./action.ts";
import { identifyCaller } from "./calling-agent.ts";
import { card } from "../base/card.ts";
import { scrub } from "../views/agent-view.ts";
import { FactoryError, plural } from "../base/util.ts";
import { readPlanMessages, resolveRecipient, sendPlanMessage, type MessageSenderParty, type PlanMessage } from "../notify/plan-messages.ts";
import { livePlans, supervisedPlans } from "../plan/plan-supervisors.ts";
import { requireBrainstorm } from "../plan/brainstorm.ts";

/** Who calls, and the primary checkout of the repository whose brainstorm the call is about. */
type Caller = { repo: string; party: MessageSenderParty };

async function callingParty(repo: string | undefined, context: ActionContext): Promise<Caller> {
  const { repo: brainstormRepo, identity } = await identifyCaller(repo, context);
  switch (identity.role) {
    case "orchestrator":
      throw new FactoryError("refused", "only a supervisor, an architect or the planner has messages, not the orchestrator");
    case "architect":
      return { repo: brainstormRepo, party: { kind: "architect", plan: identity.plan } };
    case "planner":
      return { repo: brainstormRepo, party: { kind: "planner", run: identity.run } };
    case "supervisor": {
      const brainstorm = requireBrainstorm(brainstormRepo);
      const live = await livePlans(brainstorm, await supervisedPlans(brainstorm, identity.session));
      return { repo: brainstormRepo, party: { kind: "supervisor", session: identity.session, plan: live.at(-1)?.id ?? null } };
    }
  }
}

/** The messages the caller sent and those to it (a supervisor's plans, the planner), newest first. */
async function messagesOf({ repo, party }: Caller): Promise<PlanMessage[]> {
  const brainstorm = requireBrainstorm(repo);
  const supervisedRecords = party.kind === "supervisor" ? await supervisedPlans(brainstorm, party.session) : [];
  const supervised = new Set(supervisedRecords.map((plan) => plan.id));
  const isSentByCaller = ({ from }: PlanMessage) =>
    (from.kind === "supervisor" && party.kind === "supervisor" && from.session === party.session) ||
    (from.kind === "architect" && party.kind === "architect" && from.plan === party.plan) ||
    (from.kind === "planner" && party.kind === "planner");
  const isSentToCaller = ({ to }: PlanMessage) => (to.kind === "planner" ? party.kind === "planner" : supervised.has(to.plan));
  const messages = await readPlanMessages(repo);
  return messages.filter((message) => isSentByCaller(message) || isSentToCaller(message)).reverse();
}

function senderLabel(from: MessageSenderParty): string {
  if (from.kind === "planner") return "the planner";
  if (from.plan === null) return "a supervisor";
  return `the ${from.kind} of ${from.plan}`;
}

function messageText({ id, at, from, to, text, deliveredAt }: PlanMessage): string {
  const recipient = to.kind === "planner" ? "the planner" : to.plan;
  const delivery = deliveredAt === null ? ", not delivered yet" : "";
  const header = scrub(`**${senderLabel(from)} to ${recipient}** (${at}${delivery})`);
  return `${header} · message ${id}\n${text}`;
}

export const MESSAGES = namespace({
  name: "messages",
  actions: {
    "messages.send": action({
      summary: "Write to the supervisor of a plan or to the planner",
      help: [
        "- Answers {id, to} once the message is stored; it reaches its recipient once, also after a restart. There are no broadcasts",
        "- `planner` always means the planner; a plan of that name is addressed by its record id",
        "- An answer to a supervisor or an architect goes to the plan the message shows as its sender",
        "- A message has no effect on plans, waves or links: an agreement counts only once it is in the graph, a specification or a contract",
        "- Refused: a name several live plans have; a landed or cancelled plan; a plan no session supervises; a plan you supervise yourself",
      ].join("\n"),
      params: {
        repo: opt(REPO),
        to: str({ description: "`planner`, a plan's name or a plan record's id" }),
        text: str({ description: "The message, not blank" }),
      },
      mutates: true,
      run: async (params, context) => {
        const { repo, party } = await callingParty(params.repo, context);
        const to = await resolveRecipient(repo, params.to);
        const { id } = await sendPlanMessage({ repo, from: party, to, text: params.text });
        return { id, to };
      },
      view: ({ to }, params) => {
        const recipient = to.kind === "planner" ? "the planner" : `plan ${params.to}`;
        return card("action", "quiet", `message to ${recipient}`, { text: params.text });
      },
    }),
    "messages.list": action({
      summary: "List the messages sent to or by you, newest first",
      help: "- Answers {messages}: each {id, at, from, to, text, deliveredAt}, texts in full; a plan is named by its record id",
      params: { repo: opt(REPO) },
      mutates: false,
      run: async (params, context) => ({ messages: await messagesOf(await callingParty(params.repo, context)) }),
      view: ({ messages }) => card("action", "quiet", plural(messages.length, "message"), { text: messages.map(messageText).join("\n\n") }),
    }),
  },
  toolBlurb:
    '"messages.send" when plans touch each other: it writes to one plan\'s supervisor or to the planner (no broadcasts), and what you agree counts only once it is in the graph, a specification or a contract.',
});
