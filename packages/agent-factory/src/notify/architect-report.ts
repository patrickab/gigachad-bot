/**
 * Tells the supervisor of each other plan whose goals' links an architect's turn changed what changed there, why and how
 * to object (contract architect-planning), as one message of the repository's pool from the supervisor of the architect's
 * plan. Reads the changes from the specification log alone, where each write of `plan/graph-apply.ts` for an architect has
 * the author `architect` and ends its reason with its plan and turn; there is no second record of them.
 * - A change is the net difference the turn's own writes made: what it changed back, and what others wrote, is none
 * - Writes with consecutive seqs are compared as one, so that the writes of a batch are judged on their end state
 * - What cannot be told goes to `log` and keeps nothing else from being told
 * - A message's id is derived from turn and supervisor, so that a repeated report stores none twice
 * Sends through `agents/message-client.ts` to who `plan/plan-supervisors.ts` names; reads links by the rules of
 * `wave-graph/goal-links.ts`.
 */
import type { PostAddress } from "harness-bridge/message-pools";
import type { Action, Item } from "memory-store";
import { postMessage } from "../agents/message-client.ts";
import { derivedMessageId, poolName, postAddress } from "../agents/messages.ts";
import { errorText, FactoryError } from "../base/util.ts";
import { requireBrainstorm, type Brainstorm } from "../plan/brainstorm.ts";
import { livePlans, supervisorOf } from "../plan/plan-supervisors.ts";
import { goalLinksOf } from "../wave-graph/goal-links.ts";

/** `repo`: the brainstorm's; `plan`: the id of the architect's plan record. */
export type PlanTurn = { repo: string; plan: string; turn: string };

/** A link's reason; null: none was given; undefined: there is no link. */
type LinkReason = string | null | undefined;
/** A link before the turn's first write that changed it and after its last one. */
type LinkChange = { before: LinkReason; after: LinkReason };
type GoalChange = {
  title: string;
  planName: string;
  /** By the id of the goal linked to. */
  links: Map<string, LinkChange>;
  reasons: Set<string>;
};
type Goals = Map<string, Item>;

const isChanged = ({ before, after }: LinkChange): boolean => before !== after;

/** Changes `goals` by one line of the specification log. */
function applyAction(goals: Goals, { op, id, data, seq, at, by }: Action): void {
  const present = goals.get(id!);
  if (op === "add") goals.set(id!, { ...data, id: id!, seq, at, by });
  if (op === "edit" && present) goals.set(id!, { ...present, ...data, seq, at, by });
  if (op === "remove" || op === "purge") goals.delete(id!);
}

const linkReasons = (goal: Item, goals: Goals): Map<string, LinkReason> =>
  new Map(goalLinksOf(goal, [...goals.values()]).map((link) => [link.id, link.reason]));

/** The writes of one turn, in runs of consecutive seqs. */
function writeGroups(actions: readonly Action[], isOfTurn: (action: Action) => boolean): Action[][] {
  const groups: Action[][] = [];
  let previousSeq: number | null = null;
  for (const action of actions.filter(isOfTurn)) {
    if (previousSeq === action.seq - 1) groups.at(-1)!.push(action);
    else groups.push([action]);
    previousSeq = action.seq;
  }
  return groups;
}

/** Adds what the writes of one group changed, from the goals `before` them to the goals `after` them. */
function addGroupChanges(changes: Map<string, GoalChange>, group: readonly Action[], before: Goals, after: Goals, turnMark: string): void {
  for (const { id, reason } of group) {
    const [earlier, later] = [before.get(id!), after.get(id!)];
    if (earlier === undefined || later === undefined) continue;
    const change = changes.get(id!) ?? { title: "", planName: "", links: new Map(), reasons: new Set() };
    changes.set(id!, change);
    change.title = String(later.title);
    change.planName = String(later.plan_name);
    change.reasons.add(reason!.slice(0, -turnMark.length));

    const [earlierLinks, laterLinks] = [linkReasons(earlier, before), linkReasons(later, after)];
    for (const to of new Set([...earlierLinks.keys(), ...laterLinks.keys()])) {
      const link = { before: earlierLinks.get(to), after: laterLinks.get(to) };
      if (!isChanged(link)) continue;
      // Not `??`: undefined is a value here, the link's absence before the turn.
      const first = change.links.get(to) ?? link;
      change.links.set(to, { before: first.before, after: link.after });
    }
  }
}

/** What the turn changed, by goal id. */
function turnChanges(actions: readonly Action[], { plan, turn }: PlanTurn): Map<string, GoalChange> {
  const turnMark = ` (plan ${plan}, run ${turn})`;
  const isOfTurn = ({ by, reason }: Action): boolean => by === "architect" && (reason?.endsWith(turnMark) ?? false);
  const goals: Goals = new Map();
  const changes = new Map<string, GoalChange>();
  let applied = 0;
  const applyUpTo = (seq: number): void => {
    for (; applied < actions.length && actions[applied]!.seq <= seq; applied++) applyAction(goals, actions[applied]!);
  };

  for (const group of writeGroups(actions, isOfTurn)) {
    applyUpTo(group[0]!.seq - 1);
    const before = new Map(goals);
    applyUpTo(group.at(-1)!.seq);
    addGroupChanges(changes, group, before, goals, turnMark);
  }
  return changes;
}

function linkText(to: string, { before, after }: LinkChange): string {
  if (before === undefined) return `now needs ${to}`;
  return after === undefined ? `no longer needs ${to}` : `needs ${to} for a new reason`;
}

/** The lines of the goals with a net change, by the name of their plan. */
function linesByPlan(changes: ReadonlyMap<string, GoalChange>): Map<string, string[]> {
  const plans = new Map<string, string[]>();
  for (const [id, { title, planName, links, reasons }] of changes) {
    const linkTexts = [...links].filter(([, link]) => isChanged(link)).map(([to, link]) => linkText(to, link));
    if (linkTexts.length === 0) continue;
    const line = `- ${id} "${title}": ${linkTexts.join(", ")}. Reason: ${[...reasons].join("; ")}`;
    plans.set(planName, [...(plans.get(planName) ?? []), line]);
  }
  return plans;
}

function requireSupervisor(plan: Item): string {
  const session = supervisorOf(plan);
  if (session === undefined) throw new FactoryError("refused", `no session supervises plan ${plan.id}`);
  return session;
}

/** The session that supervises the live plan named `planName`; names are not unique, so the latest such plan. */
async function supervisorOfPlanNamed(brainstorm: Brainstorm, planName: string): Promise<string> {
  const records = await brainstorm.logs.plan.state();
  const namesakes = records.filter((record) => record.plan_name === planName);
  const plan = (await livePlans(brainstorm, namesakes)).at(-1);
  if (plan === undefined) throw new FactoryError("not_found", `no live plan ${planName}`);
  return requireSupervisor(plan);
}

/** Tells each supervisor of the other plans the turn changed what changed there and why; none changed: tells nobody. `log`: the runner's log. */
export async function reportArchitectChanges(planTurn: PlanTurn, log: (text: string) => void): Promise<void> {
  const { repo, plan, turn } = planTurn;
  const brainstorm = requireBrainstorm(repo);
  const ownPlan = await brainstorm.logs.plan.get(plan);
  if (!ownPlan) throw new FactoryError("not_found", `no plan ${plan} in the brainstorm of ${repo}`);
  const changedPlans = linesByPlan(turnChanges(await brainstorm.logs.specification.since(0), planTurn));
  changedPlans.delete(String(ownPlan.plan_name));
  if (changedPlans.size === 0) return;

  const planTextsBySession = new Map<string, string[]>();
  for (const [planName, lines] of changedPlans) {
    try {
      const session = await supervisorOfPlanNamed(brainstorm, planName);
      const planText = [`Plan ${planName}:`, ...lines].join("\n");
      planTextsBySession.set(session, [...(planTextsBySession.get(session) ?? []), planText]);
    } catch (error) {
      log(`architect turn ${turn}: the supervisor of plan ${planName} was not told: ${errorText(error)}`);
    }
  }

  const sender = postAddress({ role: "supervisor", session: requireSupervisor(ownPlan) });
  for (const [session, planTexts] of planTextsBySession) {
    await tellSupervisor({ planTurn, architectPlanName: String(ownPlan.plan_name), sender, session, planTexts }).catch((error: unknown) =>
      log(`architect turn ${turn}: the supervisor session ${session} was not told: ${errorText(error)}`),
    );
  }
}

type SupervisorReport = { planTurn: PlanTurn; architectPlanName: string; sender: PostAddress; session: string; planTexts: readonly string[] };

async function tellSupervisor({ planTurn: { repo, turn }, architectPlanName, sender, session, planTexts }: SupervisorReport): Promise<void> {
  const text = [
    `The architect of plan ${architectPlanName} changed the links of your plans' goals:`,
    ...planTexts,
    `To object: change it back with \`graph.apply\`, or write with \`intercom\` to the supervisor of plan ${architectPlanName}, ${sender}.`,
  ].join("\n");
  await postMessage({
    id: derivedMessageId(turn, session),
    kind: "message",
    pool: poolName({ kind: "repository", repo }),
    from: sender,
    to: postAddress({ role: "supervisor", session }),
    text,
  });
}
