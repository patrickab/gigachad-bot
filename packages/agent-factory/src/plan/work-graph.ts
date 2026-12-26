/**
 * The work graph of a brainstorm (contract work-graph): its plans, their waves and those waves' tasks as nodes with one
 * state, what each waits for, its progress and what the owner may do to it.
 * - A plan's state, `why` and links are its standing's (`plan-standing.ts`); a wave's and a task's are judged here
 * - A wave hangs under the first plan record that claims its store; a wave of no plan record is left out
 * - A wave links to its upstream waves, of any plan (contract wave-links). A link is fulfilled once it no longer holds
 *   back the wave's next step: its start, then its merge. An upstream without a wave is no link, only named in `why`
 * - A wave not started, or built and held back from its merge, is judged by the upstreams that hold it. Behind a
 *   cancelled, deleted or stuck one it reads stuck, since none of these goes on by itself
 * - A final wave waits for nothing: its links are read from the records and all fulfilled, no upstream is looked up
 * - A started wave or task waits (`waitingFor`) while its base's gate proof runs, or it waits for cores or a pi-slot
 *   and nothing is at work. Of a wave only its tasks' own runners count: a reviewer or orchestrator counts as running
 *   also while it queues for its pi-slot
 * Pure: `brainstormAnswer` (`views/brainstorm-answer.ts`) gathers the input: the looks its relation graph is built from
 * and the upstreams of `wave/wave-links.ts`.
 */
import type { Item } from "memory-store";
import type { BrainstormItem, BrainstormLook, SlotWait, State, WaveStage, WaveView, WorkAction, WorkGraph, WorkLink, WorkNode } from "../answers.ts";
import { isFinal } from "../task/state.ts";
import { goalLinksOf } from "../wave-graph/goal-links.ts";
import { upstreamsHolding, upstreamText, type WaveUpstream } from "../wave/wave-links.ts";
import { waveFinal } from "../wave/wave-record.ts";
import { waveTitle } from "./brainstorm-graph.ts";
import type { PlanStanding } from "./plan-standing.ts";

/** `failure`: why the task is blocked (`TaskView.failure`), null when unknown. */
export type WorkTaskInput = Pick<WaveView["tasks"][number], "key" | "id" | "title" | "after" | "state" | "interrupted"> & { failure: string | null; waitingForSlot?: SlotWait };
type WaveFields = "id" | "tag" | "title" | "plan" | "specifications" | "stage" | "reason" | "detail" | "after" | "interrupted" | "stuck" | "counts";
/**
 * `isBuilt`: what `WaveFold` says. `isProofRunning`: its tasks may not start yet, the gate proof of its base runs.
 * `after` is read only of a final wave without goals; any other wave's links are its `upstreams` or its goals'.
 */
export type WorkWaveInput = Pick<WaveView, WaveFields | "waitingForSlot"> & { isStarted: boolean; isBuilt: boolean; isProofRunning: boolean; tasks: WorkTaskInput[] };
/**
 * `standings`: of every plan record (`planStandings`). `waves`: in declared order.
 * `upstreams`: of every wave not final (`waveUpstreams`), by wave id.
 */
export type WorkGraphInput = { logs: Pick<BrainstormLook["logs"], "plan" | "specification">; standings: ReadonlyMap<string, PlanStanding>; waves: WorkWaveInput[]; upstreams: ReadonlyMap<string, readonly WaveUpstream[]> };

type Judgement = Pick<WorkNode, "state" | "why" | "waitingFor">;
/** Something that holds a node back, as `why` names it; `isStandstill`: it does not go on by itself. */
type Obstacle = { text: string; isStandstill: boolean };
/** An obstacle that is a node itself, whose own judgement tells whether it goes on. */
type AwaitedNode = { key: string; name: string };
/** A wave or task. `own`: its judgement by itself; null while what it waits for decides. */
type Dependent = { key: string; own: Judgement | null; awaited: (AwaitedNode | Obstacle)[] };

/** The waves under a plan, in declared order. */
type WavesOf = (plan: BrainstormItem) => readonly WorkWaveInput[];

const claimedStores = (plan: BrainstormItem) => plan.factory_plans as string[];
const isTaskOver = (state: State | "pending"): boolean => state !== "pending" && isFinal(state);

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

/** The judgement of a node held back by `obstacles`, all of them named. */
function judgeWaiting(obstacles: readonly Obstacle[]): Judgement {
  if (obstacles.length === 0) return { state: "waiting", why: null };
  const isStuck = obstacles.some(({ isStandstill }) => isStandstill);
  // Two goals of one wave may need the same upstream.
  const names = [...new Set(obstacles.map(({ text }) => text))];
  return { state: isStuck ? "stuck" : "waiting", why: `it waits for ${names.join("; ")}` };
}

/** The judgement of each dependent by key, those without one of their own along what they wait for. */
function judgeDependents(dependents: readonly Dependent[]): Map<string, Judgement> {
  const byKey = new Map(dependents.map((dependent) => [dependent.key, dependent]));
  const judgements = new Map<string, Judgement>();
  const obstacleOf = ({ key, name }: AwaitedNode): Obstacle => {
    const { state } = judge(byKey.get(key)!);
    const isStandstill = state === "cancelled" || state === "stuck";
    return { text: isStandstill ? `${name}, which is ${state}` : name, isStandstill };
  };
  const judge = (dependent: Dependent): Judgement => {
    const known = judgements.get(dependent.key);
    if (known !== undefined) return known;
    // Ends the walk on a cycle, which only a hand-edited log holds.
    judgements.set(dependent.key, { state: "waiting", why: null });
    const obstacles = dependent.awaited.map((awaited) => ("key" in awaited ? obstacleOf(awaited) : awaited));
    const judgement = dependent.own ?? judgeWaiting(obstacles);
    judgements.set(dependent.key, judgement);
    return judgement;
  };
  dependents.forEach(judge);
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
  if (state === "draft") return ["approve", "park"];
  return ["withdraw"];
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

/** A wave's judgement by itself; null while its upstreams decide: it is queued, or `isMergeHeld` with nothing at work. */
function judgeWave({ stage, reason, detail, interrupted, stuck, isProofRunning, waitingForSlot, tasks }: WorkWaveInput, isMergeHeld: boolean): Judgement | null {
  if (stage === "merged") return { state: "done", why: null };
  if (stage === "cancelled") return { state: "cancelled", why: null };
  if (interrupted) return { state: "stuck", why: "its runner ended: the wave needs a retry" };
  if (stage === "queued") return null;
  if (stage === "blocked") return { state: "stuck", why: `it is blocked: ${detail ?? reason ?? "no reason is recorded"}` };
  if (stuck) return { state: "stuck", why: "its remaining tasks wait for a cancelled one: they can never start" };
  if (isProofRunning) return waitingFor("proof");
  if (waitingForSlot !== undefined && !tasks.some(isTaskAtWork)) return waitingFor(waitingForSlot);
  if (isMergeHeld) return null;
  return { state: "running", why: null };
}

/** The upstreams that hold back the wave's next step: its start, once started its merge. */
function holdingUpstreams(wave: WorkWaveInput, upstreams: readonly WaveUpstream[]): WaveUpstream[] {
  return upstreamsHolding(wave.isStarted ? "merge" : "start", upstreams);
}

/** What the upstream holds back with; `nodeIds`: the waves that are nodes. */
function awaitedUpstream(upstream: WaveUpstream, nodeIds: ReadonlySet<string>): AwaitedNode | Obstacle {
  const { wave, state } = upstream;
  const text = upstreamText(upstream);
  if (state === "cancelled" || state === "deleted") return { text, isStandstill: true };
  if (wave === null) return { text, isStandstill: false };
  if (nodeIds.has(wave.id)) return { key: wave.id, name: text };
  return wave.stage === "blocked" ? { text: `${text}, which is stuck`, isStandstill: true } : { text, isStandstill: false };
}

/** The first link to each wave: two goals of a wave may need the same upstream, and one goal two goals of it. */
function firstPerWave(links: readonly WorkLink[]): WorkLink[] {
  return links.filter(({ id }, index) => links.findIndex((other) => other.id === id) === index);
}

/** The links of a wave not final to the upstreams that have a wave. */
function openWaveLinks(wave: WorkWaveInput, upstreams: readonly WaveUpstream[]): WorkLink[] {
  const holding = new Set(holdingUpstreams(wave, upstreams));
  return upstreams.flatMap((upstream) => (upstream.wave === null ? [] : [{ id: upstream.wave.id, reason: upstream.link.reason, fulfilled: !holding.has(upstream) }]));
}

/** The links of a final wave, all fulfilled: its goals' to the waves that serve the goals they name, else those its record names. */
function finalWaveLinks(wave: WorkWaveInput, specifications: readonly Item[], waveIdOfGoal: ReadonlyMap<string, string>): WorkLink[] {
  const goalIds = new Set(wave.specifications ?? []);
  if (goalIds.size === 0) return wave.after.map((id) => ({ id, reason: null, fulfilled: true }));
  const goals = specifications.filter(({ id }) => goalIds.has(id));
  const linksToOthers = goals.flatMap((goal) => goalLinksOf(goal, specifications)).filter(({ id }) => !goalIds.has(id));
  return linksToOthers.flatMap(({ id, reason }) => {
    const waveId = waveIdOfGoal.get(id);
    return waveId === undefined ? [] : [{ id: waveId, reason, fulfilled: true }];
  });
}

/** The current wave of each goal in the goal's plan: the newest not cancelled, else the newest cancelled one. */
function currentWaveIds(plans: readonly BrainstormItem[], wavesOf: WavesOf, specifications: readonly Item[]): Map<string, string> {
  return new Map(specifications.flatMap((goal) => {
    const planWaves = plans.filter((plan) => plan.plan_name === goal.plan_name).flatMap(wavesOf);
    const serving = planWaves.filter((wave) => wave.specifications?.includes(goal.id));
    const current = serving.findLast((wave) => wave.stage !== "cancelled") ?? serving.at(-1);
    return current === undefined ? [] : [[goal.id, current.id] as const];
  }));
}

/** The nodes of every plan's waves, plan by plan. */
function waveNodes(plans: readonly BrainstormItem[], wavesOf: WavesOf, { logs, upstreams }: WorkGraphInput): WorkNode[] {
  const waves = plans.flatMap(wavesOf);
  const nodeIds = new Set(waves.map(({ id }) => id));
  const upstreamsOf = (wave: WorkWaveInput) => upstreams.get(wave.id) ?? [];
  const judgements = judgeDependents(waves.map((wave) => {
    const holding = waveFinal(wave.stage) ? [] : holdingUpstreams(wave, upstreamsOf(wave));
    const isAtRest = wave.stage === "building" && wave.isBuilt && wave.tasks.every(({ state }) => isTaskOver(state));
    const own = judgeWave(wave, isAtRest && holding.length > 0);
    return { key: wave.id, own, awaited: holding.map((upstream) => awaitedUpstream(upstream, nodeIds)) };
  }));
  // SAFETY: `goalLinksOf` reads fields of the stored specification records, which these items are.
  const specifications = logs.specification.items as Item[];
  const waveIdOfGoal = currentWaveIds(plans, wavesOf, specifications);
  const linksOf = (wave: WorkWaveInput) => (waveFinal(wave.stage) ? finalWaveLinks(wave, specifications, waveIdOfGoal) : openWaveLinks(wave, upstreamsOf(wave)));
  const nodeOf = (wave: WorkWaveInput, parent: string): WorkNode => {
    const judgement = judgements.get(wave.id)!;
    const progress = progressOf(wave.counts.done, wave.counts.total, judgement.state);
    return { kind: "wave", id: wave.id, title: waveTitle(wave), ...judgement, progress, parent, after: firstPerWave(linksOf(wave)), actions: [] };
  };
  return plans.flatMap((plan) => wavesOf(plan).map((wave) => nodeOf(wave, plan.id)));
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
  const unmergedSiblings = (task: WorkTaskInput): AwaitedNode[] => siblingKeys(task).filter((key) => !isMerged(key)).map((key) => ({ key, name: `the task "${byKey.get(key)!.title}"` }));
  const goneSiblings = (task: WorkTaskInput): Obstacle[] => task.after.filter((key) => !byKey.has(key)).map((key) => ({ text: `the task ${key}, which is gone`, isStandstill: true }));
  const judgements = judgeDependents(tasks.map((task) => ({ key: task.key, own: judgeTask(task, stage), awaited: [...unmergedSiblings(task), ...goneSiblings(task)] })));
  return tasks.map((task) => {
    const after = siblingKeys(task).map((key) => ({ id: byKey.get(key)!.id, reason: null, fulfilled: isMerged(key) }));
    return { kind: "task", id: task.id, title: task.title, ...judgements.get(task.key)!, progress: null, parent: waveId, after, actions: [] };
  });
}

/** Every plan, then every wave by plan, then every task by wave. */
export function workGraph(input: WorkGraphInput): WorkGraph {
  const plans = input.logs.plan.items;
  const claimingPlanId = (wave: WorkWaveInput) => plans.find((plan) => wave.plan !== null && claimedStores(plan).includes(wave.plan))?.id;
  const wavesByPlan = Map.groupBy(input.waves, claimingPlanId);
  const wavesOf: WavesOf = (plan) => wavesByPlan.get(plan.id) ?? [];
  const nodes = [
    ...plans.map((plan) => planNode(plan, input)),
    ...waveNodes(plans, wavesOf, input),
    ...plans.flatMap((plan) => wavesOf(plan).flatMap(taskNodes)),
  ];
  return { nodes };
}
