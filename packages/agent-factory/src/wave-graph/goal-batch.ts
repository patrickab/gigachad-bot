/**
 * The pure rules of a batch of graph changes (contract graph-batch): which record writes lead to its end state, and why
 * it may not. The batch is judged on that end state only, so it may turn a link around or move two linked goals,
 * although one change alone would close a loop. Links are read, written and judged by the rules of `goal-links.ts`.
 * A record without `after` implies its links by its plan, so a move writes out the links it would otherwise change.
 * Who may change what, whether a goal started and whether a record is stale are the caller's to judge.
 */
import type { Item } from "memory-store";
import { goalLinkLines, goalLinksOf, linkFaults, type GoalLink } from "./goal-links.ts";

export type GraphChange =
  | { op: "link"; goal: string; to: string; reason: string }
  | { op: "unlink"; goal: string; to: string; reason: string }
  /** `plan`: the id of an open plan record. */
  | { op: "move"; goal: string; plan: string; reason: string };

/** One write of a goal's record; `reason` holds the reasons of all its changes, one line. */
export type GoalEdit = { id: string; data: { after?: string[]; plan_name?: string }; reason: string };

type Move = Extract<GraphChange, { op: "move" }>;
type LinkChange = Exclude<GraphChange, Move>;
type Draft = { data: GoalEdit["data"]; reasons: Set<string> };

/** What a change sets; two changes of the same subject contradict each other. */
function subjectOf(change: GraphChange): string {
  return change.op === "move" ? `the plan of ${change.goal}` : `the link ${change.goal} -> ${change.to}`;
}

function reasonFaults(change: GraphChange): string[] {
  const reason = change.reason.trim();
  if (reason === "") return [`${subjectOf(change)}: the reason is blank`];
  return /[\r\n]/.test(reason) ? [`${subjectOf(change)}: the reason must be one line`] : [];
}

/** Why the batch is malformed whatever the records hold (code `invalid`): empty, a blank or multi-line reason, two changes that contradict each other. */
export function batchFaults(changes: readonly GraphChange[]): string[] {
  if (changes.length === 0) return ["the batch is empty"];
  const subjects = changes.map(subjectOf);
  const repeatedSubjects = new Set(subjects.filter((subject, index) => subjects.indexOf(subject) !== index));
  return [...changes.flatMap(reasonFaults), ...[...repeatedSubjects].map((subject) => `two changes set ${subject}`)];
}

const unknownGoalText = (id: string): string => `${id} names no live specification`;

/** The record writes of one batch, collected goal by goal, with the faults met on the way. */
class BatchDraft {
  readonly faults: string[] = [];
  private readonly drafts = new Map<string, Draft>();
  private readonly goals: ReadonlyMap<string, Item>;

  constructor(private readonly specifications: readonly Item[]) {
    this.goals = new Map(specifications.map((specification) => [specification.id, specification]));
  }

  move({ goal, plan, reason }: Move, planNames: ReadonlyMap<string, string>): void {
    const specification = this.goals.get(goal);
    const planName = planNames.get(plan);
    if (specification === undefined) this.faults.push(unknownGoalText(goal));
    if (planName === undefined) this.faults.push(`${plan} names no plan`);
    if (specification === undefined || planName === undefined) return;
    if (specification.plan_name === planName) this.faults.push(`${goal} already is in the plan ${planName}`);
    else this.edit(goal, { plan_name: planName }, reason);
  }

  /** Writes out the present links of every record whose implied links the moves would change. */
  keepImpliedLinks(moves: readonly Move[]): void {
    const movedSpecifications = this.endState();
    for (const [index, specification] of this.specifications.entries()) {
      const presentLines = goalLinkLines(goalLinksOf(specification, this.specifications));
      const movedLines = goalLinkLines(goalLinksOf(movedSpecifications[index]!, movedSpecifications));
      if (presentLines.join("\n") === movedLines.join("\n")) continue;
      const origins = new Set([specification.id, ...((specification.from as string[] | undefined) ?? [])]);
      for (const move of moves.filter((move) => origins.has(move.goal))) this.edit(specification.id, { after: presentLines }, move.reason);
    }
  }

  changeLink(change: LinkChange): void {
    const { op, goal, to, reason } = change;
    const specification = this.goals.get(goal);
    if (specification === undefined) {
      this.faults.push(unknownGoalText(goal));
      return;
    }
    const links = goalLinksOf({ ...specification, ...this.drafts.get(goal)?.data }, this.endState());
    const isLinked = links.some((link) => link.id === to);
    if (op === "unlink" && !isLinked) this.faults.push(`${goal} has no link to ${to}`);
    // Checked here: a stored line would read an id with a colon as another id and a reason.
    else if (op === "link" && !this.goals.has(to)) this.faults.push(`${goal}: ${unknownGoalText(to)}`);
    else {
      const link: GoalLink = { id: to, reason: reason.trim() };
      const replacedLinks = isLinked ? links.map((present) => (present.id === to ? link : present)) : [...links, link];
      const changedLinks = op === "link" ? replacedLinks : links.filter((present) => present.id !== to);
      this.edit(goal, { after: goalLinkLines(changedLinks) }, reason);
    }
  }

  edits(): GoalEdit[] {
    return [...this.drafts].map(([id, { data, reasons }]) => ({ id, data, reason: [...reasons].join("; ") }));
  }

  /** All records as they would be after the writes so far. */
  endState(): Item[] {
    return this.specifications.map((specification) => ({ ...specification, ...this.drafts.get(specification.id)?.data }));
  }

  private edit(id: string, data: GoalEdit["data"], reason: string): void {
    const draft = this.drafts.get(id) ?? { data: {}, reasons: new Set<string>() };
    this.drafts.set(id, { data: { ...draft.data, ...data }, reasons: draft.reasons.add(reason.trim()) });
  }
}

/** The edits that lead to the batch's end state, at most one per goal, and every fault by the records (code `refused`), those of `linkFaults` on the end state included. `planNames`: plan name by plan record id. */
export function goalEdits(specifications: readonly Item[], changes: readonly GraphChange[], planNames: ReadonlyMap<string, string>): { edits: GoalEdit[]; faults: string[] } {
  const draft = new BatchDraft(specifications);
  const moves = changes.filter((change) => change.op === "move");
  for (const move of moves) draft.move(move, planNames);
  draft.keepImpliedLinks(moves);
  for (const change of changes.filter((change) => change.op !== "move")) draft.changeLink(change);
  const edits = draft.edits();
  const changedIds = new Set(edits.map((edit) => edit.id));
  return { edits, faults: [...draft.faults, ...linkFaults(draft.endState(), changedIds)] };
}
