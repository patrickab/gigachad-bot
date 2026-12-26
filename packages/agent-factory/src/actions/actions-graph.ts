/**
 * The graph namespace (contract graph-action), the graph of waves of a repository's open plans: `graph.get` reads it
 * (`plan/graph.ts`), `graph.apply` changes it in one batch (`plan/graph-apply.ts`).
 * - `graph.apply` writes as the supervisor of the calling session: the author's role never comes from the params
 */
import { arr, obj, oneOf, opt, type Static, str } from "harness-bridge/schema";
import { action, namespace, primaryOf, REPO } from "./action.ts";
import { card, type CardRow } from "../base/card.ts";
import { FactoryError, plural } from "../base/util.ts";
import { requireBrainstorm } from "../plan/brainstorm.ts";
import { applyGraph, type GraphApplied, type GraphChange } from "../plan/graph-apply.ts";
import { readGraph, type GraphAnswer, type GraphGoal } from "../plan/graph.ts";

const TITLE_CHARS = 60;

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
function goalState({ wave, isStarted }: GraphGoal): string {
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
      params: { repo: { ...REPO, description: "A path inside the brainstorm's repository. Default: the current directory" } },
      mutates: false,
      run: async (params, { cwd }) => readGraph(requireBrainstorm(await primaryOf(params.repo, cwd))),
      view: graphCard,
    }),
    "graph.apply": action({
      summary: "Change links between goals and move goals to another plan, all in one batch or nothing",
      help: [
        "- Judged on the state the batch ends in: it may turn a link around or move two linked goals",
        "- A move takes a goal that has not started, between two plans that are both approved or both not. Its links stay; its queued wave goes without a notice and the other plan declares a new one",
        "- Answers `{revision, goals, plans, notes}`: the revision for the next batch, the changed goals as `graph.get` shows them, the ids of their plans, and what a change does not do or others changed meanwhile",
        "- Refused, with every fault named and nothing written:",
        "  - refused, the text starting with `stale:`: a goal or plan the batch touches changed after `revision`; read `graph.get` again and rebuild the batch",
        "  - refused: goals or plans that would wait for each other, an unknown goal, a move of a started goal or one whose wave holds tasks, a plan that is not open, an approved plan left without a goal",
        "  - invalid: an empty batch, a blank reason, an unknown revision, changes that contradict each other, a call without a session",
        "  - not_found: the repository has no brainstorm",
      ].join("\n"),
      params: {
        repo: { ...REPO, description: "A path inside the brainstorm's repository. Default: the current directory" },
        revision: str({ description: "The `revision` of the graph.get or graph.apply answer the batch is built on" }),
        changes: arr(CHANGE_ITEM, { description: "The batch's changes" }),
      },
      mutates: true,
      run: async (params, { cwd, env, origin }) => {
        if (!origin) throw new FactoryError("invalid", "graph.apply needs the calling session (origin): its changes are logged as that session's");
        const batch = { revision: params.revision, changes: graphChanges(params.changes) };
        return applyGraph(await primaryOf(params.repo, cwd), batch, { role: "supervisor", session: origin }, { env });
      },
      view: appliedCard,
    }),
  },
  toolBlurb: '"graph.get" shows every open plan with its goals: their waves and which goals each waits for; "graph.apply" changes those links and moves goals that have not started between plans.',
});
