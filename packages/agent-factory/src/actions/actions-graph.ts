/**
 * The graph namespace (contracts graph-action and graph-agents), the graph of waves of a repository's open plans:
 * `graph.get` reads it and `graph.goal` one goal or one of its contracts (`plan/graph.ts`), `graph.apply` changes it in
 * one batch (`plan/graph-apply.ts`).
 * - The text of `graph.goal` is not scrubbed (`factory-tool.ts`): agents read specification and contract word for word
 * - `graph.apply` writes as the calling supervisor, architect, orchestrator or planner (`calling-agent.ts`): the
 *   author never comes from the params
 */
import { basename } from "node:path";
import { arr, obj, oneOf, opt, type Static, str } from "harness-bridge/schema";
import { action, namespace, REPO } from "./action.ts";
import type { PlanSpecification } from "../answers.ts";
import { brainstormRepoOfCall, callingAgent } from "./calling-agent.ts";
import { card, type CardRow } from "../base/card.ts";
import { FactoryError, plural, short } from "../base/util.ts";
import { requireBrainstorm } from "../plan/brainstorm.ts";
import { applyGraph, type GraphApplied, type GraphChange } from "../plan/graph-apply.ts";
import { readGoal, readGraph, type GoalDetails, type GraphAnswer, type GraphGoal } from "../plan/graph.ts";
import { specificationMarkdown } from "../plan/plan-store.ts";
import { readContract } from "../wave/contracts.ts";

const TITLE_CHARS = 60;

/** Optional: a default filled in from the caller's folder would refuse an agent whose folder is of another repository. */
const BRAINSTORM_REPO = opt({ ...REPO, description: "A path inside the brainstorm's repository. Default: an agent's own, else the current directory's" });

/** One object for every op: agents fill in a flat shape more reliably than a union, so `graphChanges` checks the fields per op. */
const CHANGE_ITEM = obj({
  op: oneOf(["link", "unlink", "move"], { description: "link: `goal` needs the result of `to`, an existing link gets the new reason; unlink: it no longer does; move: `goal` goes to `plan`" }),
  goal: str({ description: "The id of the specification that changes" }),
  to: opt(str({ description: "link and unlink only, required there: the id of the specification it needs, of any open plan" })),
  plan: opt(str({ description: "move only, required there: the id of the open plan record it goes to" })),
  reason: str({ description: "Why, one line" }),
});

/** The changes by their op; `invalid`, naming every one that lacks its op's field or holds another's. */
function graphChanges(items: readonly Static<typeof CHANGE_ITEM>[]): GraphChange[] {
  const faults: string[] = [];
  const changes = items.flatMap(({ op, goal, to, plan, reason }, index): GraphChange[] => {
    if (op === "move" && plan !== undefined && to === undefined) return [{ op, goal, plan, reason }];
    if (op !== "move" && to !== undefined && plan === undefined) return [{ op, goal, to, reason }];
    faults.push(`change ${index + 1} (${op} ${goal}) takes ${op === "move" ? "plan and no to" : "to and no plan"}`);
    return [];
  });
  if (faults.length > 0) throw new FactoryError("invalid", `graph.apply: ${faults.join("; ")}`);
  return changes;
}

const shortTitle = (title: string) => (title.length <= TITLE_CHARS ? title : `${title.slice(0, TITLE_CHARS - 1)}…`);

/** The stage of its wave; said to be not started where the stage does not tell. */
function goalState({ wave, isStarted }: Pick<GraphGoal, "wave" | "isStarted">): string {
  if (wave === null) return "no wave";
  const isStageSilent = !isStarted && wave.stage !== "queued" && wave.stage !== "cancelled";
  return isStageSilent ? `${wave.stage}, not started` : wave.stage;
}

function goalRow(goal: GraphGoal): CardRow {
  const links = goal.links.length === 0 ? "" : ` · after ${goal.links.map((link) => link.to).join(", ")}`;
  return { label: goal.id, text: `${goalState(goal)} · ${shortTitle(goal.title)}${links}` };
}

function graphCard({ revision, plans }: GraphAnswer) {
  const goalCount = plans.reduce((count, plan) => count + plan.goals.length, 0);
  const title = `${plural(plans.length, "open plan")}, ${plural(goalCount, "goal")} · revision ${revision}`;
  const rows = plans.flatMap((plan) => [{ label: plan.id, text: `plan ${plan.name} (${plan.approved ? "approved" : "draft"})` }, ...plan.goals.map(goalRow)]);
  return card("plan", "quiet", title, { rows });
}

function appliedCard({ revision, goals, plans, notes }: GraphApplied) {
  const rows = [...goals.map(goalRow), { label: "plans", text: plans.join(", ") }, ...notes.map((text) => ({ label: "note", text }))];
  return card("plan", "quiet", `graph changed: ${plural(goals.length, "goal")} · revision ${revision}`, { rows });
}

/** `graph.goal` without `contract`. */
type GoalAnswer = Omit<GoalDetails, "record" | "contracts"> & {
  id: string;
  title: string;
  /** The goal as the plan's document shows it. */
  specification: string;
  /** The names of its contracts. */
  contracts: string[];
};

/** `graph.goal` with `contract`. */
type GoalContractAnswer = { id: string; contract: { name: string; facts: { path: string; text: string }[] } };

function goalAnswer({ record, contracts, ...details }: GoalDetails): GoalAnswer {
  // Not `planSpecificationOf`: it throws for a repository that is gone, and the text names none
  const specification = specificationMarkdown(record as typeof record & PlanSpecification);
  return { id: record.id, title: String(record.title), specification, ...details, contracts: contracts.map(({ name }) => name) };
}

async function goalContractAnswer({ record, contracts }: GoalDetails, name: string): Promise<GoalContractAnswer> {
  const contract = contracts.find((each) => each.name === name);
  if (contract === undefined) {
    const names = contracts.map((each) => each.name).join(", ") || "none";
    throw new FactoryError("not_found", `${record.id} has no contract ${name}; its contracts: ${names}`);
  }
  const facts = await readContract(contract.store, contract.name);
  return { id: record.id, contract: { name, facts: [...facts].map(([path, text]) => ({ path, text })) } };
}

function goalCard(answer: GoalAnswer | GoalContractAnswer) {
  if ("contract" in answer) {
    const { name, facts } = answer.contract;
    const text = facts.map((fact) => `**${fact.path}**\n\n${fact.text}`).join("\n\n");
    return card("plan", "quiet", `contract ${name} of ${answer.id}`, { text });
  }
  const { id, plan, repo, wave, needs, neededBy, contracts, specification } = answer;
  const linkRows = (label: string, links: GoalDetails["needs"]) => links.map(({ goal, reason }) => ({ label, text: reason === null ? goal : `${goal}: ${reason}` }));
  const rows = [
    { label: "plan", text: `${plan.name} (${plan.status})` },
    { label: "state", text: wave === null ? goalState(answer) : `${goalState(answer)} · wave ${short(wave.id)} ${wave.tag}` },
    ...(repo === null ? [] : [{ label: "repository", text: basename(repo) }]),
    ...linkRows("needs", needs),
    ...linkRows("needed by", neededBy),
    { label: "contracts", text: contracts.join(", ") || "none" },
  ];
  return card("plan", "quiet", `goal ${id}`, { rows, text: specification });
}

export const GRAPH = namespace({
  name: "graph",
  actions: {
    "graph.get": action({
      summary: "The goals of all open plans, each with its wave and what it waits for",
      help: [
        "- Open plans: not landed, not cancelled and not parked; drafts are included",
        "- Answers `{repo, revision, plans: {id, name, approved, goals: {id, title, repo, wave: {id, tag, stage} | null, isStarted, links: {to, reason}[]}[]}[]}`",
        "  - `revision`: the state of the records this answer was read from",
        "  - `goals[].repo`: null for the brainstorm's own repository; `wave`: the goal's current one; `links`: the goals it needs, those of landed plans left out",
        "- Refused (not_found) when the repository has no brainstorm",
      ].join("\n"),
      params: { repo: BRAINSTORM_REPO },
      mutates: false,
      run: async (params, context) => readGraph(requireBrainstorm(await brainstormRepoOfCall(params.repo, context))),
      view: graphCard,
    }),
    "graph.goal": action({
      summary: "One goal in full: its specification, links and contract names, or one of its contracts",
      help: [
        "- Also reads goals of landed, parked and cancelled plans. Specification and contract are word for word",
        "- Answers `{id, title, specification, plan: {id, name, status}, repo, wave, isStarted, needs: {goal, reason}[], neededBy: {goal, reason}[], contracts}`",
        "- With `contract`, answers `{id, contract: {name, facts: {path, text}[]}}`",
        "- Refused (not_found): a repository without a brainstorm, an unknown goal, a contract the goal does not have (the message names those it has)",
      ].join("\n"),
      params: {
        repo: BRAINSTORM_REPO,
        goal: str({ description: "The id of the specification" }),
        contract: opt(str({ description: "graph.goal: the name of one of the goal's contracts, to read it in full" })),
      },
      mutates: false,
      run: async (params, context) => {
        const brainstorm = requireBrainstorm(await brainstormRepoOfCall(params.repo, context));
        const details = await readGoal(brainstorm, params.goal);
        return params.contract === undefined ? goalAnswer(details) : goalContractAnswer(details, params.contract);
      },
      view: goalCard,
    }),
    "graph.apply": action({
      summary: "Change links between goals and move goals to another plan, all in one batch or nothing",
      help: [
        "- Judged on the state the batch ends in: it may turn a link around or move two linked goals",
        "- A move takes a goal that has not started, between two plans that are both approved or both not. Its links stay; its queued wave goes without a notice and the other plan declares a new one",
        "- Answers `{revision, goals, plans, notes}`: the revision for the next batch, the changed goals as `graph.get` shows them, the ids of their plans, and notes",
        "  - `notes`: what a change does not do, the contracts a moved goal no longer has, a plan that now waits as a whole for another one, and what others changed meanwhile",
        "- Refused, with every fault named and nothing written:",
        "  - refused, the text starting with `stale:`: a goal or plan the batch touches changed after `revision`; read `graph.get` again and rebuild the batch",
        "  - refused: goals or plans that would wait for each other, an unknown goal, a move of a started goal or one whose wave holds tasks, a plan that is not open, an approved plan left without a goal, a change outside the caller's rights, another repository than an agent's own",
        "  - invalid: an empty batch, a blank reason, an unknown revision, changes that contradict each other, a call without a session",
        "  - not_found: the repository has no brainstorm",
      ].join("\n"),
      params: {
        repo: BRAINSTORM_REPO,
        revision: str({ description: "The `revision` of the graph.get or graph.apply answer the batch is built on" }),
        changes: arr(CHANGE_ITEM, { description: "The batch's changes" }),
      },
      mutates: true,
      run: async (params, context) => {
        const { repo, author } = await callingAgent(params.repo, context);
        const batch = { revision: params.revision, changes: graphChanges(params.changes) };
        return applyGraph(repo, batch, author, { env: context.env });
      },
      view: appliedCard,
    }),
  },
  toolBlurb:
    '"graph.get" shows every open plan with its goals: their waves and which goals each waits for; "graph.goal" reads one goal or one of its contracts in full; "graph.apply" changes those links and moves goals that have not started between plans.',
});
