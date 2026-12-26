/**
 * The messages namespace (contract plan-messages): `messages.send` to the supervisor of a plan or to the planner, and
 * `messages.list` of the caller's own messages, over the store `notify/plan-messages.ts`.
 * - `callingParty` is the one place that says who calls: from the calling session or the agent values, never a parameter
 * - An architect is named by its plan's store in its values and by the plan record's id in a message. Nobody writes to
 *   it, so it only finds what it sent
 * - The agent's text of `messages.list` is not scrubbed (`factory-tool.ts`), so its view scrubs all but the messages
 *   and their ids, by which the notice of a long message (`notify/notify.ts`) names it
 */
import { opt, str } from "harness-bridge/schema";
import { action, namespace, primaryOf, REPO, type ActionContext } from "./action.ts";
import { AGENT_VALUE, agentValue } from "../base/agent-values.ts";
import { card } from "../base/card.ts";
import { scrub } from "../views/agent-view.ts";
import { FactoryError, plural } from "../base/util.ts";
import { newestLivePlanId, readPlanMessages, resolveRecipient, sendPlanMessage, supervisedPlanIds, type MessageSenderParty, type PlanMessage } from "../notify/plan-messages.ts";
import { requireBrainstorm } from "../plan/brainstorm.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { planRecordOf } from "../plan/plan-store.ts";

/** Who calls, and the primary checkout of the repository whose brainstorm the call is about. */
type Caller = { repo: string; party: MessageSenderParty };

async function callingArchitect(store: string, repo: string | undefined, cwd: string | undefined): Promise<Caller> {
  const state = await readPlanState(store);
  if (state === null) throw new FactoryError("not_found", `${store} is no plan store`);
  const isOtherRepo = repo !== undefined && (await primaryOf(repo, cwd)) !== state.brainstormRepo;
  if (isOtherRepo) throw new FactoryError("refused", `an architect writes in ${state.brainstormRepo}, whose brainstorm holds its plan`);
  const { record } = await planRecordOf(state);
  return { repo: state.brainstormRepo, party: { kind: "architect", plan: record.id } };
}

async function callingParty(repo: string | undefined, { cwd, origin }: ActionContext): Promise<Caller> {
  const architectStore = agentValue(AGENT_VALUE.architectPlan);
  if (architectStore !== undefined) return callingArchitect(architectStore, repo, cwd);

  const role = agentValue(AGENT_VALUE.agentRole) ?? "supervisor";
  if (role !== "supervisor") throw new FactoryError("refused", `only a supervisor or an architect has messages, not the ${role}`);
  if (origin === undefined) throw new FactoryError("refused", "messages need a calling session");

  const primary = await primaryOf(repo ?? ".", cwd);
  const brainstorm = requireBrainstorm(primary);
  const plan = await newestLivePlanId(brainstorm, await supervisedPlanIds(brainstorm, origin));
  return { repo: primary, party: { kind: "supervisor", session: origin, plan } };
}

/** The messages the caller sent, and for a supervisor those to the plans it supervises, newest first. */
async function messagesOf({ repo, party }: Caller): Promise<PlanMessage[]> {
  const brainstorm = requireBrainstorm(repo);
  const supervised = new Set(party.kind === "supervisor" ? await supervisedPlanIds(brainstorm, party.session) : []);
  const isSentByCaller = ({ from }: PlanMessage) =>
    (from.kind === "supervisor" && party.kind === "supervisor" && from.session === party.session) ||
    (from.kind === "architect" && party.kind === "architect" && from.plan === party.plan);
  const isSentToCaller = ({ to }: PlanMessage) => to.kind === "plan" && supervised.has(to.plan);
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
