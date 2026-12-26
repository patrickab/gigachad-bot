/**
 * The work graph of a brainstorm (contract work-graph): its plans, their waves and those waves' tasks as nodes with one
 * state, what each waits for among its siblings, its progress and what the owner may do to it.
 * - A plan's state, `why` and links are its standing's (`plan-standing.ts`); a wave's and a task's are judged here
 * - A wave hangs under the first plan record that claims its store; a wave of no plan record is left out
 * - A wave or task not started is judged by what it waits for; a dependency that is no sibling is only named in `why`
 * - A started wave's links stay fulfilled, also when the wave it builds on is blocked later
 * - A started wave or task waits (`waitingFor`) while its base's gate proof runs, or it waits for cores or a pi-slot
 *   and nothing is at work. Of a wave only its tasks' own runners count: a reviewer or orchestrator counts as running
 *   also while it queues for its pi-slot
 * Pure: `brainstormAnswer` (`views/brainstorm-answer.ts`) gathers the input, the looks its relation graph is built from.
 */
import type { BrainstormItem, BrainstormLook, SlotWait, WaveStage, WaveView, WorkAction, WorkGraph, WorkLink, WorkNode } from "../answers.ts";
import { short } from "../base/util.ts";
import { waveTitle } from "./brainstorm-graph.ts";
import type { PlanStanding } from "./plan-standing.ts";

/** `failure`: why the task is blocked (`TaskView.failure`), null when unknown. */
export type WorkTaskInput = Pick<WaveView["tasks"][number], "key" | "id" | "title" | "after" | "state" | "interrupted"> & { failure: string | null; waitingForSlot?: SlotWait };
type WaveFields = "id" | "tag" | "title" | "plan" | "specifications" | "stage" | "reason" | "detail" | "after" | "interrupted" | "stuck" | "counts";
/** `isBuilt`: what `WaveFold` says. `isProofRunning`: its tasks may not start yet, the gate proof of its base runs. */
export type WorkWaveInput = Pick<WaveView, WaveFields | "waitingForSlot"> & { isStarted: boolean; isBuilt: boolean; isProofRunning: boolean; tasks: WorkTaskInput[] };
/** What is known of a wave outside the plan of the wave that names it. */
export type OtherWave = { tag: string; stage: WaveStage; isBuilt: boolean };
/**
 * `standings`: of every plan record (`planStandings`). `waves`: in declared order.
 * `otherWaves`: the waves read by id, whatever their plan; `waves` may be among them.
 */
export type WorkGraphInput = { logs: Pick<BrainstormLook["logs"], "plan" | "specification">; standings: ReadonlyMap<string, PlanStanding>; waves: WorkWaveInput[]; otherWaves: ReadonlyMap<string, OtherWave> };

type Judgement = Pick<WorkNode, "state" | "why" | "waitingFor">;
/** A dependency that still holds a node back; `gone`: it was removed. */
type Awaited = { name: string; state: WorkNode["state"] | "gone" };
/** A wave or task among its siblings. `own`: its judgement once it started or ended, else null: what it waits for decides. */
type Sibling = { key: string; name: string; own: Judgement | null; awaitedSiblings: string[]; awaitedOthers: Awaited[] };

const claimedStores = (plan: BrainstormItem) => plan.factory_plans as string[];
/** Whether a wave after it may start. */
const mayBeBuiltOn = ({ stage, isBuilt }: Pick<OtherWave, "stage" | "isBuilt">): boolean => isBuilt && stage !== "cancelled";
const link = (id: string, fulfilled: boolean): WorkLink => ({ id, reason: null, fulfilled });

const WAITING_WHY: Record<NonNullable<WorkNode["waitingFor"]>, string> = {
  proof: "its tasks start once the gate proof of its base passed",
  cores: "it waits for free cores",
  "pi-slot": "it waits for a free work folder",
};
const waitingFor = (what: NonNullable<WorkNode["waitingFor"]>): Judgement => ({ state: "waiting", why: WAITING_WHY[what], waitingFor: what });

/** Its coder or its merge is under way; a task under review is the wave reviewer's work. */
function isTaskAtWork({ state, interrupted, waitingForSlot }: WorkTaskInput): boolean {
  const isOwnStep = state === "running" || state === "merging";
  return isOwnStep && !interrupted && waitingForSlot === undefined;
}

/** The judgement of a node that waits for `awaited`: stuck behind one that does not go on by itself. */
function judgeWaiting(awaited: readonly Awaited[]): Judgement {
  if (awaited.length === 0) return { state: "waiting", why: null };
  const blockers = awaited.filter(({ state }) => state === "gone" || state === "cancelled" || state === "stuck");
  if (blockers.length > 0) return { state: "stuck", why: `it waits for ${blockers.map(({ name, state }) => `${name}, which is ${state}`).join("; ")}` };
  return { state: "waiting", why: `it waits for ${awaited.map(({ name }) => name).join("; ")}` };
}

/** The judgement of each sibling by key, those not started along what they wait for. */
function judgeSiblings(siblings: readonly Sibling[]): Map<string, Judgement> {
  const byKey = new Map(siblings.map((sibling) => [sibling.key, sibling]));
  const judgements = new Map<string, Judgement>();
  const judge = (sibling: Sibling): Judgement => {
    const known = judgements.get(sibling.key);
    if (known !== undefined) return known;
    // Ends the walk on a cycle, which only a hand-edited log holds.
    judgements.set(sibling.key, { state: "waiting", why: null });
    const awaitedSiblings = sibling.awaitedSiblings.map((key) => byKey.get(key)!).map((awaited) => ({ name: awaited.name, state: judge(awaited).state }));
    const judgement = sibling.own ?? judgeWaiting([...awaitedSiblings, ...sibling.awaitedOthers]);
    judgements.set(sibling.key, judgement);
    return judgement;
  };
  siblings.forEach(judge);
  return judgements;
}

/** Null without parts; a done node has done them all, whatever was declared after it. */
function progressOf(done: number, total: number, state: WorkNode["state"]): WorkNode["progress"] {
  if (total === 0) return null;
  return { done: state === "done" ? total : done, total };
}

function planActions({ state, isStarted }: PlanStanding): WorkAction[] {
  if (isStarted) return [];
  if (state === "parked") return ["unpark"];
  if (state === "draft") return ["approve", "edit_links", "park"];
  return ["withdraw", "edit_links"];
}

function planNode(plan: BrainstormItem, input: WorkGraphInput): WorkNode {
  const standing = input.standings.get(plan.id)!;
  const { state, why, after } = standing;
  const stores = claimedStores(plan);
  const mergedWaves = input.waves.filter((wave) => wave.stage === "merged" && wave.plan !== null && stores.includes(wave.plan));
  const mergedIds = new Set(mergedWaves.flatMap((wave) => wave.specifications ?? []));
  const specifications = input.logs.specification.items.filter((item) => item.plan_name === plan.plan_name);
  const mergedSpecifications = specifications.filter(({ id }) => mergedIds.has(id));
  const progress = progressOf(mergedSpecifications.length, specifications.length, state);
  return { kind: "plan", id: plan.id, title: String(plan.plan_name), state, why, progress, parent: null, after, actions: planActions(standing) };
}

/** A wave's judgement by itself; null while it is queued. */
function judgeWave({ stage, reason, detail, interrupted, stuck, isProofRunning, waitingForSlot, tasks }: WorkWaveInput): Judgement | null {
  if (stage === "merged") return { state: "done", why: null };
  if (stage === "cancelled") return { state: "cancelled", why: null };
  if (interrupted) return { state: "stuck", why: "its runner ended: the wave needs a retry" };
  if (stage === "queued") return null;
  if (stage === "blocked") return { state: "stuck", why: `it is blocked: ${detail ?? reason ?? "no reason is recorded"}` };
  if (stuck) return { state: "stuck", why: "its remaining tasks wait for a cancelled one: they can never start" };
  if (isProofRunning) return waitingFor("proof");
  if (waitingForSlot !== undefined && !tasks.some(isTaskAtWork)) return waitingFor(waitingForSlot);
  return { state: "running", why: null };
}

/** The dependency `id` of `wave` outside its plan, while it holds the wave back. */
function awaitedOtherWave(wave: WorkWaveInput, id: string, otherWaves: WorkGraphInput["otherWaves"]): Awaited[] {
  const other = otherWaves.get(id);
  // Not known: final and long ended, or removed. It holds only a stuck wave back.
  if (other === undefined) return wave.stuck ? [{ name: `the wave ${short(id)}`, state: "gone" }] : [];
  if (mayBeBuiltOn(other)) return [];
  const name = `the wave ${other.tag}`;
  if (other.stage === "cancelled") return [{ name, state: "cancelled" }];
  return [{ name, state: other.stage === "blocked" ? "stuck" : "running" }];
}

/** The nodes of one plan's `waves`. */
function waveNodes(planId: string, waves: readonly WorkWaveInput[], otherWaves: WorkGraphInput["otherWaves"]): WorkNode[] {
  const byId = new Map(waves.map((wave) => [wave.id, wave]));
  const isFulfilled = (wave: WorkWaveInput, id: string) => wave.isStarted || mayBeBuiltOn(byId.get(id)!);
  const siblingIds = (wave: WorkWaveInput) => [...new Set(wave.after)].filter((id) => byId.has(id));
  const judgements = judgeSiblings(waves.map((wave) => ({
    key: wave.id,
    name: `the wave ${wave.tag}`,
    own: judgeWave(wave),
    awaitedSiblings: siblingIds(wave).filter((id) => !isFulfilled(wave, id)),
    awaitedOthers: wave.after.filter((id) => !byId.has(id)).flatMap((id) => awaitedOtherWave(wave, id, otherWaves)),
  })));
  return waves.map((wave) => {
    const judgement = judgements.get(wave.id)!;
    const after = siblingIds(wave).map((id) => link(id, isFulfilled(wave, id)));
    return { kind: "wave", id: wave.id, title: waveTitle(wave), ...judgement, progress: progressOf(wave.counts.done, wave.counts.total, judgement.state), parent: planId, after, actions: [] };
  });
}

/** A task's judgement by itself; null while it has not started in a wave that goes on. */
function judgeTask({ state, interrupted, failure, waitingForSlot }: WorkTaskInput, stage: WaveStage): Judgement | null {
  if (state === "done") return { state: "done", why: null };
  const isDropped = state === "pending" && stage === "cancelled";
  if (state === "cancelled" || isDropped) return { state: "cancelled", why: null };
  if (state === "pending") return null;
  if (interrupted) return { state: "stuck", why: "its runner ended: the task needs a retry" };
  // The first line names what failed, the rest is its output.
  if (state === "blocked") return { state: "stuck", why: `it is blocked: ${failure?.split("\n")[0] ?? "it gave up after its rounds"}` };
  if (waitingForSlot !== undefined) return waitingFor(waitingForSlot);
  return { state: "running", why: null };
}

/** The nodes of one wave's tasks; a task names those it waits for by key. */
function taskNodes({ id: waveId, stage, tasks }: WorkWaveInput): WorkNode[] {
  const byKey = new Map(tasks.map((task) => [task.key, task]));
  const isMerged = (key: string) => byKey.get(key)!.state === "done";
  const siblingKeys = (task: WorkTaskInput) => [...new Set(task.after)].filter((key) => byKey.has(key));
  const judgements = judgeSiblings(tasks.map((task) => ({
    key: task.key,
    name: `the task "${task.title}"`,
    own: judgeTask(task, stage),
    awaitedSiblings: siblingKeys(task).filter((key) => !isMerged(key)),
    awaitedOthers: task.after.filter((key) => !byKey.has(key)).map((key) => ({ name: `the task ${key}`, state: "gone" as const })),
  })));
  return tasks.map((task) => {
    const after = siblingKeys(task).map((key) => link(byKey.get(key)!.id, isMerged(key)));
    return { kind: "task", id: task.id, title: task.title, ...judgements.get(task.key)!, progress: null, parent: waveId, after, actions: [] };
  });
}

/** Every plan, then every wave by plan, then every task by wave. */
export function workGraph(input: WorkGraphInput): WorkGraph {
  const plans = input.logs.plan.items;
  const claimingPlanId = (wave: WorkWaveInput) => plans.find((plan) => wave.plan !== null && claimedStores(plan).includes(wave.plan))?.id;
  const wavesByPlan = Map.groupBy(input.waves, claimingPlanId);
  const wavesOf = (plan: BrainstormItem) => wavesByPlan.get(plan.id) ?? [];
  const nodes = [
    ...plans.map((plan) => planNode(plan, input)),
    ...plans.flatMap((plan) => waveNodes(plan.id, wavesOf(plan), input.otherWaves)),
    ...plans.flatMap((plan) => wavesOf(plan).flatMap(taskNodes)),
  ];
  return { nodes };
}
