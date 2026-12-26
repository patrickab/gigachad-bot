/**
 * Tells each supervisor of the plans a planner run changed what changed there, why and how to object (contracts
 * planner-run and pool-inboxes), as one message of the repository's pool from the planner's address. Reads the changes from the specification log alone, where each write of
 * `plan/graph-apply.ts` for a planner has the author `planner` and ends its reason with its run; there is no second
 * record of them.
 * - A change is the net difference the run's own writes made: what it changed back, and what others wrote, is none
 * - Writes with consecutive seqs are compared as one, so that the writes of a batch are judged on their end state
 * - A moved goal is told to both plans; what cannot be told goes to `log` and keeps nothing else from being told
 * - A message's id is derived from run and supervisor, so that a repeated report stores none twice
 * Sends through `agents/message-client.ts` to who `plan/plan-supervisors.ts` names; reads links by the rules of
 * `wave-graph/goal-links.ts`.
 */
import { createHash } from "node:crypto";
import type { MessageId } from "harness-bridge/message-pools";
import type { Action, Item } from "memory-store";
import { postMessage } from "../agents/message-client.ts";
import { poolName, postAddress } from "../agents/messages.ts";
import { errorText, FactoryError } from "../base/util.ts";
import { requireBrainstorm, type Brainstorm } from "../plan/brainstorm.ts";
import { livePlans, supervisorOf } from "../plan/plan-supervisors.ts";
import { goalLinksOf } from "../wave-graph/goal-links.ts";

/** A value before the run's first write that changed it and after its last one. */
type Change<Value> = { before: Value; after: Value };
/** A link's reason; null: none was given; undefined: there is no link. */
type LinkReason = string | null | undefined;
type GoalChange = {
  title: string;
  plan: Change<string>;
  /** By the id of the goal linked to. */
  links: Map<string, Change<LinkReason>>;
  reasons: Set<string>;
};
type Goals = Map<string, Item>;

const isChanged = <Value>({ before, after }: Change<Value>): boolean => before !== after;

/** Changes `goals` by one line of the specification log. */
function applyAction(goals: Goals, { op, id, data, seq, at, by }: Action): void {
  const present = goals.get(id!);
  if (op === "add") goals.set(id!, { ...data, id: id!, seq, at, by });
  if (op === "edit" && present) goals.set(id!, { ...present, ...data, seq, at, by });
  if (op === "remove" || op === "purge") goals.delete(id!);
}

const linkReasons = (goal: Item, goals: Goals): Map<string, LinkReason> =>
  new Map(goalLinksOf(goal, [...goals.values()]).map((link) => [link.id, link.reason]));

/** The writes of one run, in runs of consecutive seqs. */
function writeGroups(actions: readonly Action[], isOfRun: (action: Action) => boolean): Action[][] {
  const groups: Action[][] = [];
  let previousSeq: number | null = null;
  for (const action of actions.filter(isOfRun)) {
    if (previousSeq === action.seq - 1) groups.at(-1)!.push(action);
    else groups.push([action]);
    previousSeq = action.seq;
  }
  return groups;
}

/** Adds what the writes of one group changed, from the goals `before` them to the goals `after` them. */
function addGroupChanges(changes: Map<string, GoalChange>, group: readonly Action[], before: Goals, after: Goals, runMark: string): void {
  for (const { id, reason } of group) {
    const [earlier, later] = [before.get(id!), after.get(id!)];
    if (earlier === undefined || later === undefined) continue;
    const plan = { before: String(earlier.plan_name), after: String(later.plan_name) };
    const change = changes.get(id!) ?? { title: "", plan: { before: plan.before, after: plan.before }, links: new Map(), reasons: new Set() };
    changes.set(id!, change);
    change.title = String(later.title);
    change.reasons.add(reason!.slice(0, -runMark.length));
    if (isChanged(plan)) change.plan.after = plan.after;

    const [earlierLinks, laterLinks] = [linkReasons(earlier, before), linkReasons(later, after)];
    for (const to of new Set([...earlierLinks.keys(), ...laterLinks.keys()])) {
      const link = { before: earlierLinks.get(to), after: laterLinks.get(to) };
      if (!isChanged(link)) continue;
      // Not `??`: undefined is a value here, the link's absence before the run.
      const first = change.links.get(to) ?? link;
      change.links.set(to, { before: first.before, after: link.after });
    }
  }
}

/** What run `run` changed, by goal id. */
function runChanges(actions: readonly Action[], run: string): Map<string, GoalChange> {
  const runMark = ` (run ${run})`;
  const isOfRun = ({ by, reason }: Action): boolean => by === "planner" && (reason?.endsWith(runMark) ?? false);
  const goals: Goals = new Map();
  const changes = new Map<string, GoalChange>();
  let applied = 0;
  const applyUpTo = (seq: number): void => {
    for (; applied < actions.length && actions[applied]!.seq <= seq; applied++) applyAction(goals, actions[applied]!);
  };

  for (const group of writeGroups(actions, isOfRun)) {
    applyUpTo(group[0]!.seq - 1);
    const before = new Map(goals);
    applyUpTo(group.at(-1)!.seq);
    addGroupChanges(changes, group, before, goals, runMark);
  }
  return changes;
}

function linkText(to: string, { before, after }: Change<LinkReason>): string {
  if (before === undefined) return `now needs ${to}`;
  return after === undefined ? `no longer needs ${to}` : `needs ${to} for a new reason`;
}

/** The line that tells a goal's net change; null when it has none. */
function changeLine(id: string, { title, plan, links, reasons }: GoalChange): string | null {
  const moveTexts = isChanged(plan) ? [`moved from plan ${plan.before} to plan ${plan.after}`] : [];
  const linkTexts = [...links].filter(([, link]) => isChanged(link)).map(([to, link]) => linkText(to, link));
  const texts = [...moveTexts, ...linkTexts];
  if (texts.length === 0) return null;
  return `- ${id} "${title}": ${texts.join(", ")}. Reason: ${[...reasons].join("; ")}`;
}

/** The lines of the changed goals by the name of each plan they were or are in. */
function linesByPlan(changes: ReadonlyMap<string, GoalChange>): Map<string, string[]> {
  const plans = new Map<string, string[]>();
  for (const [id, change] of changes) {
    const line = changeLine(id, change);
    if (line === null) continue;
    for (const planName of new Set([change.plan.before, change.plan.after])) {
      plans.set(planName, [...(plans.get(planName) ?? []), line]);
    }
  }
  return plans;
}

/** The session that supervises the live plan named `planName`; names are not unique, so the latest such plan. */
async function supervisorOfPlanNamed(brainstorm: Brainstorm, planName: string): Promise<string> {
  const records = await brainstorm.logs.plan.state();
  const namesakes = records.filter((record) => record.plan_name === planName);
  const plan = (await livePlans(brainstorm, namesakes)).at(-1);
  if (plan === undefined) throw new FactoryError("not_found", `no live plan ${planName}`);
  const session = supervisorOf(plan);
  if (session === undefined) throw new FactoryError("refused", `no session supervises plan ${plan.id}`);
  return session;
}

/** The same id for the same run and supervisor, in the form of a UUID as the pools demand. */
function reportId(run: string, session: string): MessageId {
  const hex = createHash("sha256").update(JSON.stringify([run, session])).digest("hex");
  const groups = [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20, 32)];
  return groups.join("-") as MessageId;
}

async function tellSupervisor(repo: string, session: string, planTexts: readonly string[], run: string): Promise<void> {
  const text = [
    "The planner changed the graph of your plans:",
    ...planTexts,
    "To object: change it back with `graph.apply`, or write to `planner` (`factory_message`), who reads it at its next run.",
  ].join("\n");
  await postMessage({
    id: reportId(run, session),
    kind: "message",
    pool: poolName({ kind: "repository", repo }),
    from: postAddress({ role: "planner", repo }),
    to: postAddress({ role: "supervisor", session }),
    text,
  });
}

/** Tells each supervisor of the plans run `run` changed what changed there and why; none changed: tells nobody. `log`: the runner's log. */
export async function reportPlannerChanges(repo: string, run: string, log: (text: string) => void): Promise<void> {
  const brainstorm = requireBrainstorm(repo);
  const changes = runChanges(await brainstorm.logs.specification.since(0), run);

  const planTextsBySession = new Map<string, string[]>();
  for (const [planName, lines] of linesByPlan(changes)) {
    try {
      const session = await supervisorOfPlanNamed(brainstorm, planName);
      const planText = [`Plan ${planName}:`, ...lines].join("\n");
      planTextsBySession.set(session, [...(planTextsBySession.get(session) ?? []), planText]);
    } catch (error) {
      log(`planner run ${run}: the supervisor of plan ${planName} was not told: ${errorText(error)}`);
    }
  }

  for (const [session, planTexts] of planTextsBySession) {
    await tellSupervisor(brainstorm.repo, session, planTexts, run).catch((error: unknown) =>
      log(`planner run ${run}: the supervisor session ${session} was not told: ${errorText(error)}`),
    );
  }
}
