/**
 * Reads the goals of a brainstorm, each joined with its current wave. Reads only.
 * - `readGraph`: the open plans as `graph.get` answers it (contract graph-action). Open: not landed, not cancelled and not
 *   parked, drafts included
 * - `readGoal`, `readSurroundings`: any goal, also of a landed plan, and what surrounds a wave (contract graph-agents)
 * - A goal's contracts: those its current wave lists and its own; without a wave, those of its store that no wave of the
 *   store lists or owns
 * - A revision stands for the last seqs of the specification and plan logs, read before the records, so that a change
 *   during the read makes a batch built on this answer stale
 * - A goal's current wave is the newest of its plan's store in its repository serving it that is not cancelled, else the
 *   newest cancelled one. An unreadable wave throws: it must never read as no wave
 * Works with the landed and cancelled state and the recorded repositories of `plan-standing.ts`, the links of
 * `wave-graph/goal-links.ts` and the contracts of `wave/contracts.ts`.
 */
import type { Item } from "memory-store";
import type { WaveStage } from "../answers.ts";
import { FactoryError } from "../base/util.ts";
import { goalLinksOf, linkChains } from "../wave-graph/goal-links.ts";
import { currentWave, servesGoals } from "../wave-graph/upstreams.ts";
import { contractKind, contractNames, waveContractName } from "../wave/contracts.ts";
import type { OpenOrEndedWave } from "../wave/wave-record.ts";
import { listWaves, planNameOf } from "../wave/wave-store.ts";
import type { PlanStatus } from "./brainstorm-graph.ts";
import { lookBrainstorm, storesOfPlan, type Brainstorm } from "./brainstorm.ts";
import { planStatusOf, planStoreWaves, recordedReposOnce } from "./plan-standing.ts";
import { storeOf } from "./plan-startable.ts";

export type GraphAnswer = {
  repo: string;
  /** Opaque. Stands for the state of the records this answer was read from; `graph.apply` takes it back. */
  revision: string;
  plans: GraphPlan[];
};

export type GraphPlan = {
  /** The plan record's id. */
  id: string;
  name: string;
  approved: boolean;
  goals: GraphGoal[];
};

export type GraphGoal = {
  /** The specification record's id. */
  id: string;
  title: string;
  /** The primary checkout; null: the brainstorm's own repository. */
  repo: string | null;
  /** Its current wave; null before one is declared. */
  wave: { id: string; tag: string; stage: WaveStage } | null;
  /** The wave has started: the goal cannot be moved, and another plan's architect may not change its links. */
  isStarted: boolean;
  /** Stored order. A link to a goal of a landed plan is left out. */
  links: { to: string; reason: string | null }[];
};

export type ContractName = { store: string; name: string };

/** One goal in full: also of a landed, parked or cancelled plan. */
export type GoalDetails = {
  /** The live specification record. */
  record: Item;
  /** `id` is empty for a plan name no plan record has. */
  plan: { id: string; name: string; status: PlanStatus };
  /** As in GraphGoal. */
  repo: string | null;
  wave: GraphGoal["wave"];
  isStarted: boolean;
  /** Its links, those to goals of landed plans included. */
  needs: { goal: string; reason: string | null }[];
  /** The goals of any plan that link to it. */
  neededBy: { goal: string; reason: string | null }[];
  /** Only names that can be read. */
  contracts: ContractName[];
};

export type RelatedGoal = GoalDetails & {
  /** `upstream`, `downstream`: through the whole chain of links, of any plan; `plan`: only of the same plan. */
  relation: "own" | "upstream" | "downstream" | "plan";
};

export type Surroundings = {
  goals: RelatedGoal[];
  /** The waves of the plan that serve no goal, e.g. fix waves. */
  wavesWithoutGoal: { id: string; tag: string; title: string; stage: WaveStage; contracts: ContractName[] }[];
};

type RevisionSeqs = { specification: number; plan: number };

const REVISION_FORMAT = /^(\d+)\.(\d+)$/;

export function revisionOf({ specification, plan }: RevisionSeqs): string {
  return `${specification}.${plan}`;
}

/** The last seqs a revision stands for; throws `invalid` for an unknown one. */
export function revisionSeqs(revision: string): RevisionSeqs {
  const match = REVISION_FORMAT.exec(revision);
  if (match === null) throw new FactoryError("invalid", `unknown revision ${JSON.stringify(revision)}: take it from graph.get`);
  return { specification: Number(match[1]), plan: Number(match[2]) };
}

/** The records and waves goals are read from. */
type GoalRecords = {
  brainstorm: Brainstorm;
  specifications: readonly Item[];
  planRecords: readonly Item[];
  seqs: RevisionSeqs;
  wavesOfStore: ReadonlyMap<string, OpenOrEndedWave[]>;
  recordedRepo: (goal: Item) => Promise<string>;
  /** Judged once per plan. */
  planStatus: (planName: string) => Promise<PlanStatus>;
};

async function readRecords(brainstorm: Brainstorm): Promise<GoalRecords> {
  // Each log's seq is read before its items.
  const look = await lookBrainstorm(brainstorm);
  const { specification: specificationLog, plan: planLog } = look.logs;
  const specifications: readonly Item[] = specificationLog.items;
  const planRecords: readonly Item[] = planLog.items;
  const wavesOfStore = await planStoreWaves(look);

  const statuses = new Map<string, Promise<PlanStatus>>();
  const planStatus = (planName: string) => {
    const record = planRecords.find((plan) => plan.plan_name === planName);
    const stores = storesOfPlan(record);
    const goals = specifications.filter((goal) => goal.plan_name === planName);
    const status = statuses.get(planName) ?? planStatusOf(brainstorm, { planName, stores, specifications: goals }, wavesOfStore);
    statuses.set(planName, status);
    return status;
  };

  const seqs = { specification: specificationLog.seq, plan: planLog.seq };
  return { brainstorm, specifications, planRecords, seqs, wavesOfStore, recordedRepo: recordedReposOnce(brainstorm), planStatus };
}

/** A goal joined with its current wave; `store`: its plan's in its repository. */
async function joinWave({ brainstorm, recordedRepo, wavesOfStore }: GoalRecords, goal: Item) {
  // The recorded path of a repository that is gone: it must not hide the other goals.
  const repo = await recordedRepo(goal);
  const store = storeOf(repo, String(goal.plan_name));
  const folds = (wavesOfStore.get(store) ?? []).map((wave) => wave.fold);
  const fold = currentWave(goal.id, folds.filter((candidate) => candidate.repo === repo));
  return {
    store,
    fold,
    repo: repo === brainstorm.repo ? null : repo,
    wave: fold === undefined ? null : { id: fold.id, tag: fold.tag, stage: fold.stage },
    isStarted: fold !== undefined && fold.started && fold.stage !== "cancelled",
  };
}

async function graphGoal(records: GoalRecords, goal: Item, landedGoalIds: ReadonlySet<string>): Promise<GraphGoal> {
  const { repo, wave, isStarted } = await joinWave(records, goal);
  const openLinks = goalLinksOf(goal, records.specifications).filter((link) => !landedGoalIds.has(link.id));
  return { id: goal.id, title: String(goal.title), repo, wave, isStarted, links: openLinks.map(({ id, reason }) => ({ to: id, reason })) };
}

export async function readGraph(brainstorm: Brainstorm): Promise<GraphAnswer> {
  const records = await readRecords(brainstorm);
  const plansWithStatus = await Promise.all(
    records.planRecords.map(async (record) => {
      const name = String(record.plan_name);
      const goals = records.specifications.filter((goal) => goal.plan_name === name);
      return { record, name, goals, status: await records.planStatus(name) };
    }),
  );
  const landedGoalIds = new Set(plansWithStatus.filter(({ status }) => status === "landed").flatMap(({ goals }) => goals.map((goal) => goal.id)));
  const openPlans = plansWithStatus.filter(({ record, status }) => status !== "landed" && status !== "cancelled" && record.parked !== "yes");

  const plans = await Promise.all(
    openPlans.map(async ({ record, name, goals }): Promise<GraphPlan> => ({
      id: record.id,
      name,
      approved: record.approved === "yes",
      goals: await Promise.all(goals.map((goal) => graphGoal(records, goal, landedGoalIds))),
    })),
  );
  return { repo: brainstorm.repo, revision: revisionOf(records.seqs), plans };
}

/** The names of the contracts a wave lists and of its own one. */
const contractsOfWave = (wave: OpenOrEndedWave["fold"]): string[] => [...new Set([...(wave.contracts ?? []), waveContractName(wave.tag)])];

async function readableContracts(store: string, names: readonly string[]): Promise<ContractName[]> {
  const kinds = await Promise.all(names.map((name) => contractKind(store, name)));
  return names.filter((_, index) => kinds[index] !== null).map((name) => ({ store, name }));
}

/** The contracts of `store` that none of its `waves` lists or owns. */
async function contractsOfNoWave(store: string, waves: readonly OpenOrEndedWave[]): Promise<ContractName[]> {
  const names = await contractNames(store);
  const takenNames = new Set(waves.flatMap((wave) => contractsOfWave(wave.fold)));
  return readableContracts(store, names.filter((name) => !takenNames.has(name)));
}

async function contractsOfGoal(records: GoalRecords, { store, fold }: { store: string; fold: OpenOrEndedWave["fold"] | undefined }): Promise<ContractName[]> {
  return fold === undefined ? contractsOfNoWave(store, records.wavesOfStore.get(store) ?? []) : readableContracts(store, contractsOfWave(fold));
}

/** The contracts of each of `goalIds` that is a live specification, by goal id. */
export async function readGoalContracts(brainstorm: Brainstorm, goalIds: readonly string[]): Promise<Map<string, ContractName[]>> {
  if (goalIds.length === 0) return new Map();
  const records = await readRecords(brainstorm);
  const goals = records.specifications.filter((goal) => goalIds.includes(goal.id));
  return new Map(await Promise.all(goals.map(async (goal) => [goal.id, await contractsOfGoal(records, await joinWave(records, goal))] as const)));
}

async function goalDetails(records: GoalRecords, goal: Item): Promise<GoalDetails> {
  const { specifications } = records;
  const planName = String(goal.plan_name);
  const planRecord = records.planRecords.find((plan) => plan.plan_name === planName);
  const joined = await joinWave(records, goal);
  const { repo, wave, isStarted } = joined;
  const needs = goalLinksOf(goal, specifications).map(({ id, reason }) => ({ goal: id, reason }));
  const neededBy = specifications.flatMap((other) =>
    goalLinksOf(other, specifications)
      .filter((link) => link.id === goal.id)
      .map(({ reason }) => ({ goal: other.id, reason })),
  );
  const contracts = await contractsOfGoal(records, joined);
  const plan = { id: planRecord?.id ?? "", name: planName, status: await records.planStatus(planName) };
  return { record: goal, plan, repo, wave, isStarted, needs, neededBy, contracts };
}

/** `not_found` for an id of no live specification. */
export async function readGoal(brainstorm: Brainstorm, goalId: string): Promise<GoalDetails> {
  const records = await readRecords(brainstorm);
  const goal = records.specifications.find((specification) => specification.id === goalId);
  if (goal === undefined) throw new FactoryError("not_found", `${goalId} is no live specification of the brainstorm of ${brainstorm.repo}`);
  return goalDetails(records, goal);
}

/** The waves of the stores that serve no goal. */
async function wavesWithoutGoal(records: GoalRecords, stores: ReadonlySet<string>): Promise<Surroundings["wavesWithoutGoal"]> {
  const wavesPerStore = await Promise.all([...stores].map(async (store) => records.wavesOfStore.get(store) ?? (await listWaves({ plan: store }))));
  const folds = wavesPerStore.flat().map((wave) => wave.fold);
  const goalless = folds.filter((fold) => !servesGoals(fold));
  return Promise.all(
    goalless.map(async (fold) => ({ id: fold.id, tag: fold.tag, title: fold.title, stage: fold.stage, contracts: await readableContracts(fold.plan!, contractsOfWave(fold)) })),
  );
}

/**
 * What surrounds a wave of the plan store `store` that serves `goalIds` (empty: a wave without goals).
 * `neededGoalIds`: the goals a wave without goals comes after; they and what they wait for are upstream.
 */
export async function readSurroundings(brainstorm: Brainstorm, store: string, goalIds: readonly string[], neededGoalIds: readonly string[] = []): Promise<Surroundings> {
  const records = await readRecords(brainstorm);
  const planName = planNameOf(store);
  const { downstreamIds, ...chains } = linkChains(records.specifications, goalIds);
  const upstreamIds = new Set([...chains.upstreamIds, ...neededGoalIds, ...linkChains(records.specifications, neededGoalIds).upstreamIds]);
  const relationOf = (goal: Item): RelatedGoal["relation"] | null => {
    if (goalIds.includes(goal.id)) return "own";
    if (upstreamIds.has(goal.id)) return "upstream";
    if (downstreamIds.has(goal.id)) return "downstream";
    return goal.plan_name === planName ? "plan" : null;
  };
  const related = records.specifications.flatMap((goal) => {
    const relation = relationOf(goal);
    return relation === null ? [] : [{ goal, relation }];
  });

  const planRecord = records.planRecords.find((plan) => plan.plan_name === planName);
  const planStores = new Set([store, ...storesOfPlan(planRecord)]);
  return {
    goals: await Promise.all(related.map(async ({ goal, relation }) => ({ ...(await goalDetails(records, goal)), relation }))),
    wavesWithoutGoal: await wavesWithoutGoal(records, planStores),
  };
}
