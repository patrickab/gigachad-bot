/**
 * The graph of the open plans of a brainstorm as `graph.get` answers it (contract graph-action): their goals, each with
 * its current wave and its links. Open: not landed, not cancelled and not parked, drafts included. Reads only.
 * - A revision stands for the last seqs of the specification and plan logs, read before the records, so that a change
 *   during the read makes a batch built on this answer stale
 * - A goal's current wave is the newest of its plan's store in its repository serving it that is not cancelled, else the
 *   newest cancelled one. An unreadable wave throws: it must never read as no wave
 * Works with the landed and cancelled state of `plan-standing.ts` and the links of `wave-graph/goal-links.ts`.
 */
import type { Item } from "memory-store";
import type { WaveStage } from "../answers.ts";
import { FactoryError } from "../base/util.ts";
import { goalLinksOf } from "../wave-graph/goal-links.ts";
import type { WaveFile } from "../wave/wave-record.ts";
import { lookBrainstorm, type Brainstorm } from "./brainstorm.ts";
import { planStatusOf, planStoreWaves } from "./plan-standing.ts";
import { storeOf } from "./plan-startable.ts";
import { specificationRepo } from "./plan-store.ts";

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
  /** The wave has started: the goal cannot be moved and the planner leaves it as it is. */
  isStarted: boolean;
  /** Stored order. A link to a goal of a landed plan is left out. */
  links: { to: string; reason: string | null }[];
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

/** `waves`: of the goal's plan store, oldest first. */
function currentWave(goalId: string, repo: string, waves: readonly WaveFile[]) {
  const serving = waves.map((wave) => wave.fold).filter((fold) => fold.repo === repo && fold.specifications?.includes(goalId));
  return serving.findLast((fold) => fold.stage !== "cancelled") ?? serving.at(-1);
}

async function graphGoal(brainstorm: Brainstorm, goal: Item, specifications: readonly Item[], wavesOfStore: ReadonlyMap<string, WaveFile[]>, landedGoalIds: ReadonlySet<string>): Promise<GraphGoal> {
  // A repository that is gone counts by its recorded path: it must not hide the rest of the graph.
  const repo = await specificationRepo(brainstorm, goal).catch(() => String(goal.repo));
  const wave = currentWave(goal.id, repo, wavesOfStore.get(storeOf(repo, String(goal.plan_name))) ?? []);
  const openLinks = goalLinksOf(goal, specifications).filter((link) => !landedGoalIds.has(link.id));
  return {
    id: goal.id,
    title: String(goal.title),
    repo: repo === brainstorm.repo ? null : repo,
    wave: wave === undefined ? null : { id: wave.id, tag: wave.tag, stage: wave.stage },
    isStarted: wave !== undefined && wave.started && wave.stage !== "cancelled",
    links: openLinks.map(({ id, reason }) => ({ to: id, reason })),
  };
}

export async function readGraph(brainstorm: Brainstorm): Promise<GraphAnswer> {
  // Each log's seq is read before its items.
  const look = await lookBrainstorm(brainstorm);
  const { specification: specificationLog, plan: planLog } = look.logs;
  const specifications: readonly Item[] = specificationLog.items;
  const wavesOfStore = await planStoreWaves(look);

  const plansWithStatus = await Promise.all(
    planLog.items.map(async (record: Item) => {
      const name = String(record.plan_name);
      const goals = specifications.filter((goal) => goal.plan_name === name);
      const parts = { planName: name, stores: record.factory_plans as string[], specifications: goals };
      return { record, name, goals, status: await planStatusOf(brainstorm, parts, wavesOfStore) };
    }),
  );
  const landedGoalIds = new Set(plansWithStatus.filter(({ status }) => status === "landed").flatMap(({ goals }) => goals.map((goal) => goal.id)));
  const openPlans = plansWithStatus.filter(({ record, status }) => status !== "landed" && status !== "cancelled" && record.parked !== "yes");

  const plans = await Promise.all(
    openPlans.map(async ({ record, name, goals }): Promise<GraphPlan> => ({
      id: record.id,
      name,
      approved: record.approved === "yes",
      goals: await Promise.all(goals.map((goal) => graphGoal(brainstorm, goal, specifications, wavesOfStore, landedGoalIds))),
    })),
  );
  return { repo: brainstorm.repo, revision: revisionOf({ specification: specificationLog.seq, plan: planLog.seq }), plans };
}
