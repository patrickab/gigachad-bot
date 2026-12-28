/**
 * Changes the graph of the open plans in one batch, completely or not at all (contracts graph-action, graph-batch): links
 * between goals, and goals moved to another plan. The one function behind `graph.apply`, for every author.
 * - Order of a write: the plan-records lock, the unstarted waves of the moved goals held (`withUnstartedWaves`), one
 *   append of the specification log. Inside the append come all checks, then the removal of those waves, then the edits:
 *   a cut after the removal leaves goals without a wave, which the due plans' sweep declares, never one with two
 * - The plan-records lock is not reentrant: what may take it (`linksChanged`, `startApprovedPlan`) runs after it is free
 * - The graph is read once under that lock, before the append: nobody but its holder starts a wave of a goal, approves or
 *   renames a plan. An edit of a goal that comes in between has a seq after the revision, so the batch is stale
 * - The answer's notes name the contracts a moved goal loses and each plan the batch newly made wait for another one
 * - A record is stale by the log lines written on it after the revision; other records never count
 * - After the write nothing undoes it: a plan that does not start is a note, a graph that does not read an error saying
 *   that the batch stands
 * The rules of the batch itself are `wave-graph/goal-batch.ts`; what an author may change and what the plans allow is here.
 */
import type { Action, Item } from "memory-store";
import { errorText, FactoryError } from "../base/util.ts";
import type { RunnerEnv } from "../task/launch.ts";
import { batchFaults, goalEdits, type GoalEdit, type GraphChange } from "../wave-graph/goal-batch.ts";
import { withUnstartedWaves } from "../wave/wave-remove.ts";
import { requireBrainstorm, sessionsOf, withPlanRecordsLock, type Brainstorm } from "./brainstorm.ts";
import { readGoalContracts, readGraph, revisionSeqs, type ContractName, type GraphAnswer, type GraphGoal, type GraphPlan } from "./graph.ts";
import { withLinksChanged } from "./link-changes.ts";
import { startApprovedPlan } from "./plan-approval.ts";

export type { GraphChange };

export type GraphAuthor =
  | { role: "supervisor"; session: string }
  /** `plan`: the plan record's id. */
  | { role: "architect"; plan: string; run: string }
  | { role: "orchestrator"; wave: string }
  | { role: "planner"; run: string };

export type GraphApplied = {
  /** The revision after the batch: the next batch may name it. */
  revision: string;
  /** The changed goals as `graph.get` shows them now. */
  goals: GraphGoal[];
  /** The ids of the plans whose goals changed; for a move both plans. */
  plans: string[];
  /** Sentences on what a change does or does not do, and on what others changed since the batch's revision. */
  notes: string[];
};

type GraphBatch = { revision: string; changes: readonly GraphChange[] };
type Move = Extract<GraphChange, { op: "move" }>;
type OpenGoal = { plan: GraphPlan; goal: GraphGoal };
/** A plan that lands only once its target holds these goals of another plan. */
type PlanWait = { plan: string; awaitedPlan: string; goalIds: string[] };
/** What the plans held when the batch got the plan-records lock. */
type PlansBefore = {
  graph: GraphAnswer;
  planRecords: readonly Item[];
  openGoals: ReadonlyMap<string, OpenGoal>;
  waits: ReadonlyMap<string, PlanWait>;
  contractsOfMovedGoals: ReadonlyMap<string, ContractName[]>;
};
/** `stale`: what changed of the records the batch touches. `edits` counts only without faults. */
type Judgement = { stale: string[]; faults: string[]; edits: GoalEdit[] };
type WrittenBatch = { before: PlansBefore; changedIds: string[]; writtenSeqs: ReadonlySet<number> };

const movesOf = (changes: readonly GraphChange[]): Move[] => changes.filter((change) => change.op === "move");

/** Writes the batch and lets the factory act on it; `context.env` is the environment of the runners that starts. */
export async function applyGraph(repo: string, batch: GraphBatch, author: GraphAuthor, { env }: { env?: RunnerEnv }): Promise<GraphApplied> {
  const malformed = batchFaults(batch.changes);
  if (malformed.length > 0) throw new FactoryError("invalid", `the batch is malformed: ${malformed.join("; ")}`);
  const brainstorm = requireBrainstorm(repo);
  await requireKnownRevision(brainstorm, batch.revision);

  const origin = author.role === "supervisor" ? author.session : undefined;
  const { answer: written, notes } = await withLinksChanged(brainstorm, { env, origin }, () => writeBatch(brainstorm, batch, author, env));
  const startNotes = await startPlansOfMovedGoals(brainstorm, batch, written, { env, origin });
  return appliedAnswer(brainstorm, batch, written, [...notes, ...startNotes]);
}

/** Throws `invalid` for a revision the logs have not reached: against it nothing would ever be stale. */
async function requireKnownRevision({ logs }: Brainstorm, revision: string): Promise<void> {
  const seqs = revisionSeqs(revision);
  const isReached = seqs.specification <= (await logs.specification.lastSeq()) && seqs.plan <= (await logs.plan.lastSeq());
  if (!isReached) throw new FactoryError("invalid", `unknown revision ${revision}: this repository's records have not reached it; take it from graph.get`);
}

function writeBatch(brainstorm: Brainstorm, batch: GraphBatch, author: GraphAuthor, env: RunnerEnv | undefined): Promise<WrittenBatch> {
  const { specification: specificationLog } = brainstorm.logs;
  return withPlanRecordsLock(brainstorm.repo, async () => {
    const before = await plansBefore(brainstorm, batch);
    let areWavesHeld = false;
    const appendEdits = async (removeAll: () => Promise<void>): Promise<WrittenBatch> => {
      areWavesHeld = true;
      const written = await specificationLog.appendWith(async ({ items }) => {
        const judgement = await judgeBatch(brainstorm, batch, author, before, items);
        if (judgement.stale.length > 0 || judgement.faults.length > 0) throw batchRefusal(judgement);
        await removeAll();
        const goals = new Map(items.map((item) => [item.id, item]));
        return judgement.edits.map(({ id, data, reason }) => ({
          op: "edit" as const,
          id,
          data: { ...data, ...adoption(goals.get(id), author) },
          reason: `${reason} (${authorText(author)})`,
        }));
      }, author.role);
      return { before, changedIds: written!.map((action) => action.id!), writtenSeqs: new Set(written!.map((action) => action.seq)) };
    };
    try {
      return await withUnstartedWaves(wavesToRemove(batch, before), env, appendEdits);
    } catch (error) {
      const isWaveRefusal = !areWavesHeld && error instanceof FactoryError && error.code === "refused";
      if (!isWaveRefusal) throw error;
      // Refused before the batch was judged: the message names every fault, not only those of the waves.
      const judgement = await judgeBatch(brainstorm, batch, author, before, await specificationLog.state());
      throw batchRefusal({ ...judgement, faults: [...judgement.faults, error.message] });
    }
  });
}

async function plansBefore(brainstorm: Brainstorm, { changes }: GraphBatch): Promise<PlansBefore> {
  const graph = await readGraph(brainstorm);
  const openGoals = new Map(graph.plans.flatMap((plan) => plan.goals.map((goal) => [goal.id, { plan, goal }] as const)));
  return {
    graph,
    planRecords: await brainstorm.logs.plan.state(),
    openGoals,
    waits: planWaits(graph, await brainstorm.logs.specification.state()),
    contractsOfMovedGoals: await readGoalContracts(brainstorm, movesOf(changes).map((move) => move.goal)),
  };
}

/** Which open plan waits for which other one, keyed by the pair. */
function planWaits({ plans }: GraphAnswer, specifications: readonly Item[]): Map<string, PlanWait> {
  const planNameOfGoal = new Map(specifications.map((specification) => [specification.id, String(specification.plan_name)]));
  const waits = new Map<string, PlanWait>();
  for (const { name: plan, goals } of plans) {
    for (const { to } of goals.flatMap((goal) => goal.links)) {
      const awaitedPlan = planNameOfGoal.get(to);
      if (awaitedPlan === undefined || awaitedPlan === plan) continue;
      const key = JSON.stringify([plan, awaitedPlan]);
      const goalIds = waits.get(key)?.goalIds ?? [];
      waits.set(key, { plan, awaitedPlan, goalIds: [...new Set([...goalIds, to])] });
    }
  }
  return waits;
}

/** A goal of a session's batch belongs to that session when it had no owner, as with a single edit. */
function adoption(goal: Item | undefined, author: GraphAuthor): { sessions?: string[] } {
  const isAdopted = author.role === "supervisor" && sessionsOf(goal).length === 0;
  return isAdopted ? { sessions: [author.session] } : {};
}

function authorText(author: GraphAuthor): string {
  switch (author.role) {
    case "supervisor": return `session ${author.session}`;
    case "architect": return `plan ${author.plan}, run ${author.run}`;
    case "orchestrator": return `wave ${author.wave}`;
    case "planner": return `run ${author.run}`;
  }
}

function batchRefusal({ stale, faults }: Judgement): FactoryError {
  if (stale.length === 0) return new FactoryError("refused", `the batch is refused: ${faults.join("; ")}`);
  const otherFaults = faults.length === 0 ? "" : `. Also refused: ${faults.join("; ")}`;
  return new FactoryError("refused", `stale: ${stale.join("; ")}: read graph.get again and rebuild the batch${otherFaults}`);
}

const hasUnstartedWave = ({ wave, isStarted }: GraphGoal): boolean => wave !== null && wave.stage !== "cancelled" && !isStarted;

/** The waves that go with the moves: a cancelled one stays, and a started one is a fault of the batch. */
function wavesToRemove({ changes }: GraphBatch, { openGoals }: PlansBefore): string[] {
  const goals = movesOf(changes).flatMap((move) => openGoals.get(move.goal)?.goal ?? []);
  return goals.filter(hasUnstartedWave).map((goal) => goal.wave!.id);
}

async function judgeBatch(brainstorm: Brainstorm, batch: GraphBatch, author: GraphAuthor, before: PlansBefore, specifications: readonly Item[]): Promise<Judgement> {
  const { changes } = batch;
  const planNames = new Map(before.planRecords.map((plan) => [plan.id, String(plan.plan_name)]));
  const { edits, faults: recordFaults } = goalEdits(specifications, changes, planNames);
  const goals = new Map(specifications.map((specification) => [specification.id, specification]));
  const faults = [...recordFaults, ...changes.flatMap((change) => changeFaults(change, author, before, goals, planNames)), ...moveFaults(movesOf(changes), before)];
  return { stale: await staleRecords(brainstorm, batch, edits, before.planRecords, goals), faults: [...new Set(faults)], edits };
}

/** What was written after the revision on each record the batch touches: the goals it changes or names, both plans of a move. */
async function staleRecords({ logs }: Brainstorm, { revision, changes }: GraphBatch, edits: readonly GoalEdit[], planRecords: readonly Item[], goals: ReadonlyMap<string, Item>): Promise<string[]> {
  const seqs = revisionSeqs(revision);
  const namedGoalIds = changes.flatMap((change) => (change.op === "move" ? [change.goal] : [change.goal, change.to]));
  const touchedGoalIds = new Set([...namedGoalIds, ...edits.map((edit) => edit.id)]);
  const touchedPlanIds = new Set<string>();
  for (const { goal, plan } of movesOf(changes)) {
    const sources = planRecords.filter((record) => record.plan_name === goals.get(goal)?.plan_name);
    for (const id of [plan, ...sources.map((source) => source.id)]) touchedPlanIds.add(id);
  }
  const goalWrites = (await logs.specification.since(seqs.specification)).filter((action) => touchedGoalIds.has(action.id ?? ""));
  const planWrites = (await logs.plan.since(seqs.plan)).filter((action) => touchedPlanIds.has(action.id ?? ""));
  return [...goalWrites, ...planWrites].map(writeText);
}

function writeText({ id, op, by, data }: Action): string {
  const fields = Object.keys(data ?? {}).join(", ");
  return `${id} changed after the revision (${op} by ${by}${fields === "" ? "" : `: ${fields}`})`;
}

/** Why the plans or the author's rights forbid the change; an unknown goal or plan is a fault of `goalEdits`. */
function changeFaults(change: GraphChange, author: GraphAuthor, { graph, openGoals }: PlansBefore, goals: ReadonlyMap<string, Item>, planNames: ReadonlyMap<string, string>): string[] {
  const closedPlanFault = (goalId: string): string[] => {
    const goal = goals.get(goalId);
    const isInClosedPlan = goal !== undefined && !openGoals.has(goalId);
    return isInClosedPlan ? [`${goalId} belongs to the plan ${goal.plan_name}, which is not open (landed, cancelled or parked)`] : [];
  };
  const faults = closedPlanFault(change.goal);
  if (change.op === "link") faults.push(...closedPlanFault(change.to));
  const place = openGoals.get(change.goal);
  if (place !== undefined) faults.push(...rightsFaults(change, author, place));
  if (change.op !== "move") return faults;

  const target = graph.plans.find((plan) => plan.id === change.plan);
  const isTargetClosed = target === undefined && planNames.has(change.plan);
  if (isTargetClosed) faults.push(`the plan ${change.plan} (${planNames.get(change.plan)}) is not open (landed, cancelled or parked)`);
  if (place === undefined) return faults;
  const { plan, goal } = place;
  if (goal.isStarted) faults.push(`${goal.id} has started (wave ${goal.wave!.tag}, ${goal.wave!.stage}) and can no longer be moved`);
  if (target !== undefined && target.approved !== plan.approved) {
    const approvalText = ({ name, approved }: GraphPlan) => `${name} is ${approved ? "approved" : "not approved"}`;
    faults.push(`${goal.id} can not be moved between an approved and an unapproved plan: ${approvalText(plan)}, ${approvalText(target)}`);
  }
  return faults;
}

/** What `author` may not change, by the table of the contract graph-action. */
function rightsFaults({ op }: GraphChange, author: GraphAuthor, { plan, goal }: OpenGoal): string[] {
  const isMove = op === "move";
  switch (author.role) {
    case "supervisor": return [];
    case "architect":
      if (isMove) return [`an architect moves no goal (${goal.id})`];
      return plan.id === author.plan ? [] : [`${goal.id} is no goal of the architect's plan ${author.plan}`];
    case "orchestrator":
      if (isMove) return [`an orchestrator moves no goal (${goal.id})`];
      return goal.wave?.id === author.wave ? [] : [`${goal.id} is no goal of the orchestrator's wave ${author.wave}`];
    case "planner":
      return !isMove && goal.isStarted ? [`${goal.id} has started: the planner may not change its links`] : [];
  }
}

/** Why the moves together may not be: a wave left with a part of its goals, an approved plan left without one. */
function moveFaults(moves: readonly Move[], { graph, openGoals }: PlansBefore): string[] {
  const targetOf = new Map(moves.map((move) => [move.goal, move.plan]));
  const faults: string[] = [];
  for (const move of moves) {
    const place = openGoals.get(move.goal);
    if (place === undefined || !hasUnstartedWave(place.goal)) continue;
    const { id, tag } = place.goal.wave!;
    const leftGoals = place.plan.goals.filter((goal) => goal.wave?.id === id && targetOf.get(goal.id) !== move.plan);
    if (leftGoals.length > 0) faults.push(`the wave ${tag} of ${move.goal} also serves ${leftGoals.map((goal) => goal.id).join(", ")}: move all its goals to the same plan`);
  }
  for (const { id, name, approved, goals } of graph.plans) {
    const isLeft = goals.length > 0 && goals.every((goal) => (targetOf.get(goal.id) ?? id) !== id);
    const isJoined = moves.some((move) => move.plan === id);
    if (approved && isLeft && !isJoined) faults.push(`the approved plan ${name} would be left without a goal`);
  }
  return faults;
}

/** Starts the approved plans that got a goal: the sweep of due plans passes over one that is stuck. Answers what failed. */
async function startPlansOfMovedGoals(brainstorm: Brainstorm, { changes }: GraphBatch, { before }: WrittenBatch, context: { env?: RunnerEnv; origin?: string }): Promise<string[]> {
  const targetIds = new Set(movesOf(changes).map((move) => move.plan));
  const notes: string[] = [];
  for (const { name } of before.graph.plans.filter((plan) => plan.approved && targetIds.has(plan.id))) {
    try {
      await startApprovedPlan(brainstorm.repo, name, context);
    } catch (error) {
      notes.push(`The goals were moved, but the plan ${name} did not start: ${errorText(error)}`);
    }
  }
  return notes;
}

/** The answer read back after the write and the starts, so that its revision covers what those wrote. */
async function appliedAnswer(brainstorm: Brainstorm, batch: GraphBatch, written: WrittenBatch, notes: string[]): Promise<GraphApplied> {
  const { before, changedIds } = written;
  try {
    const graph = await readGraph(brainstorm);
    const goals = new Map(graph.plans.flatMap((plan) => plan.goals).map((goal) => [goal.id, goal]));
    const sourceIds = changedIds.flatMap((id) => before.openGoals.get(id)?.plan.id ?? []);
    const targetIds = movesOf(batch.changes).map((move) => move.plan);
    return {
      revision: graph.revision,
      goals: changedIds.flatMap((id) => goals.get(id) ?? []),
      plans: [...new Set([...sourceIds, ...targetIds])],
      notes: [
        ...notes,
        ...(await lostContractNotes(brainstorm, before)),
        ...(await newWaitNotes(brainstorm, before, graph)),
        ...(await foreignChangeNotes(brainstorm, batch.revision, graph, written.writtenSeqs)),
      ],
    };
  } catch (error) {
    const heldNotes = notes.length === 0 ? "" : ` ${notes.join(" ")}`;
    throw new FactoryError("failed", `the batch was written (${changedIds.join(", ")}) and stands, do not send it again; only the graph after it can not be read: ${errorText(error)}.${heldNotes}`);
  }
}

/** Names, per moved goal, the contracts it no longer has. */
async function lostContractNotes(brainstorm: Brainstorm, { contractsOfMovedGoals, openGoals }: PlansBefore): Promise<string[]> {
  const contractsAfter = await readGoalContracts(brainstorm, [...contractsOfMovedGoals.keys()]);
  const contractKey = ({ store, name }: ContractName) => `${store}/${name}`;
  return [...contractsOfMovedGoals].flatMap(([goalId, contracts]) => {
    const keptKeys = new Set(contractsAfter.get(goalId)?.map(contractKey));
    const lostNames = contracts.filter((contract) => !keptKeys.has(contractKey(contract))).map((contract) => contract.name);
    if (lostNames.length === 0) return [];
    const oldPlan = openGoals.get(goalId)!.plan.name;
    return [`${goalId} no longer has these contracts, which stay in the store of the plan ${oldPlan}: ${lostNames.join(", ")}`];
  });
}

/** Names each plan the batch made wait for a plan it did not wait for before. */
async function newWaitNotes({ logs }: Brainstorm, { waits }: PlansBefore, graph: GraphAnswer): Promise<string[]> {
  const waitsAfter = planWaits(graph, await logs.specification.state());
  return [...waitsAfter]
    .filter(([key]) => !waits.has(key))
    .map(([, { plan, awaitedPlan, goalIds }]) => `The plan ${plan} now waits as a whole: none of it lands before its target holds ${goalIds.join(", ")} of the plan ${awaitedPlan}`);
}

/** Names the open goals and plans others changed between the two revisions: the new one covers what the caller has not read. */
async function foreignChangeNotes({ logs }: Brainstorm, revision: string, graph: GraphAnswer, writtenSeqs: ReadonlySet<number>): Promise<string[]> {
  const [from, to] = [revisionSeqs(revision), revisionSeqs(graph.revision)];
  const openIds = new Set(graph.plans.flatMap((plan) => [plan.id, ...plan.goals.map((goal) => goal.id)]));
  // What the factory writes when it starts a plan is no news to the caller.
  const isForeign = ({ id, by }: Action) => id !== undefined && openIds.has(id) && by !== "factory";
  const goalWrites = (await logs.specification.since(from.specification)).filter(({ seq }) => seq <= to.specification && !writtenSeqs.has(seq));
  const planWrites = (await logs.plan.since(from.plan)).filter(({ seq }) => seq <= to.plan);
  const changedIds = new Set([...goalWrites, ...planWrites].filter(isForeign).map((action) => action.id));
  if (changedIds.size === 0) return [];
  return [`Somebody else changed ${[...changedIds].join(", ")} since revision ${revision}, which the new revision covers: read graph.get before the next batch`];
}
