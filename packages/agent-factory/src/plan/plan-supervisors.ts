/**
 * Which session supervises a plan, a wave or a private message pool, which plans are live, and what a session is for the
 * pools (`seatHolder`): the one home of these rules. Reads only.
 * - A plan is supervised by the session its record names first
 * - A plan is live while it is neither landed nor cancelled (`planStatusOf`), drafts and parked ones included
 * - A wave is supervised by the supervisor of the plan that claims its store, else by the session that declared it
 * - An unreadable record or wave throws: it never reads as an ended plan
 * - A replaced thread of an orchestrator or a coder holds no seat; a thread its session does not name yet has just
 *   started and holds one. A session without a thread record is a coder in a Pi of its own when a task names it, else a
 *   supervisor
 * Consumes the plan records (`brainstorm.ts`), the plan stores and their waves, the thread and task records. Provides the
 * message pools (`message-kinds.ts`, `coder-kind.ts`), the planner's report and the takeover of older messages (`notify/`) their recipients.
 */
import type { SessionId } from "harness-bridge";
import type { Item } from "memory-store";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { sessionThreads } from "../agents/agent-runs.ts";
import { parsePool } from "../agents/messages.ts";
import { readThreadRecord } from "../agents/tool-server.ts";
import { TASK_ROLES } from "../answers.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { FactoryError } from "../base/util.ts";
import { readStoredTask, sessionTask, type TaskRecord } from "../task/tasks.ts";
import { orchestratorHome } from "../wave/orchestrator.ts";
import type { WaveFold } from "../wave/wave-record.ts";
import { listWaves, planNameOf, readWave } from "../wave/wave-store.ts";
import { findBrainstorm, sessionsOf, type Brainstorm } from "./brainstorm.ts";
import { planStatusOf } from "./plan-standing.ts";
import { readPlanState } from "./plan-state.ts";
import { readPlannerRun } from "./planner.ts";

/** What a session is for the pools; null: an agent without a seat. */
export type SeatHolder =
  | { role: "supervisor" }
  | { role: "orchestrator"; wave: string }
  | { role: "planner"; repo: string }
  | { role: "coder"; task: TaskRecord }
  | { role: "reviewer"; wave: string }
  | { role: "architect"; store: string }
  | null;

/** What `read` answers, null when what it names was removed. */
export async function unlessRemoved<T>(read: Promise<T>): Promise<T | null> {
  try {
    return await read;
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return null;
    throw error;
  }
}

/** Whether another engine thread took the place of `thread` in the agent's session. */
async function isReplaced(thread: SessionId, session: AgentSession): Promise<boolean> {
  const threads = await sessionThreads(session);
  return threads.includes(thread) && threads.at(-1) !== thread;
}

export async function seatHolder(session: SessionId): Promise<SeatHolder> {
  const thread = await readThreadRecord(session);
  if (thread === null) {
    const task = await sessionTask(session);
    return task === undefined ? { role: "supervisor" } : { role: "coder", task };
  }

  const { role, values } = thread;
  const wave = values[AGENT_VALUE.orchestratorWave];
  if (role === "orchestrator" && wave !== undefined) {
    const { dir, sessionId } = orchestratorHome(wave);
    return (await isReplaced(session, { dir, id: sessionId })) ? null : { role, wave };
  }
  const repo = values[AGENT_VALUE.plannerRepo];
  if (role === "planner" && repo !== undefined) {
    const run = await readPlannerRun(repo);
    const isCurrentRun = run?.id === values[AGENT_VALUE.plannerRun] && run?.endedAt === null;
    return isCurrentRun ? { role, repo } : null;
  }
  const reviewedWave = values[AGENT_VALUE.reviewWave];
  if (role === "reviewer" && reviewedWave !== undefined) return { role, wave: reviewedWave };
  const store = values[AGENT_VALUE.architectPlan];
  if (role === "architect" && store !== undefined) return { role, store };
  const taskId = values[AGENT_VALUE.taskId];
  if (TASK_ROLES.some((taskRole) => taskRole === role) && taskId !== undefined) {
    const task = await readStoredTask(taskId);
    if (task === null || (await isReplaced(session, { dir: task.sessionDir, id: task.sessionId }))) return null;
    return { role: "coder", task };
  }
  return null;
}

/** The session that supervises in the private pool `pool` now, null when nobody does. Rejects when it cannot be found out. */
export async function supervisorIn(pool: string): Promise<string | null> {
  const ref = parsePool(pool);
  if (ref?.kind === "architect") {
    const origin = (await readPlanState(ref.store))?.origin ?? null;
    return waveSupervisorLookup()({ plan: ref.store, origin });
  }
  if (ref !== null && "task" in ref) return (await readStoredTask(ref.task))?.origin ?? null;
  if (ref === null || !("wave" in ref)) throw new FactoryError("invalid", `${pool} is no private pool: expected orchestrator/<wave>, coder/<wave>/<key>, coder/<task> or architect/<plan store>`);
  const wave = (await unlessRemoved(readWave(ref.wave)))?.fold;
  return wave === undefined ? null : waveSupervisorLookup()(wave);
}

/** The session that supervises the plan: the one the factory starts it as. */
export const supervisorOf = (plan: Item): string | undefined => sessionsOf(plan)[0];

/** The plan records `session` supervises, in the order they were added. */
export async function supervisedPlans(brainstorm: Brainstorm, session: string): Promise<Item[]> {
  const plans: Item[] = await brainstorm.logs.plan.state();
  return plans.filter((plan) => supervisorOf(plan) === session);
}

/** Those of `plans`, records of `brainstorm`, that are neither landed nor cancelled, in the given order. */
export async function livePlans(brainstorm: Brainstorm, plans: readonly Item[]): Promise<Item[]> {
  if (plans.length === 0) return [];
  const specifications = await brainstorm.logs.specification.state();
  const isLive = async (plan: Item): Promise<boolean> => {
    const planName = String(plan.plan_name);
    const stores = plan.factory_plans as string[];
    const wavesOfStore = new Map(await Promise.all(stores.map(async (store) => [store, await listWaves({ plan: store })] as const)));
    const goals = specifications.filter((goal) => goal.plan_name === planName);
    const status = await planStatusOf(brainstorm, { planName, stores, specifications: goals }, wavesOfStore);
    return status !== "landed" && status !== "cancelled";
  };
  const areLive = await Promise.all(plans.map(isLive));
  return plans.filter((_, index) => areLive[index]);
}

/** The record of the plan that claims `store`, else the first one of its name: names are not unique. */
export function planOfStore(plans: readonly Item[], store: string): Item | undefined {
  const claiming = plans.find((plan) => (plan.factory_plans as string[]).includes(store));
  return claiming ?? plans.find((plan) => plan.plan_name === planNameOf(store));
}

/** Answers which session supervises a wave, null for none; one lookup reads each plan once. */
export function waveSupervisorLookup(): (wave: Pick<WaveFold, "plan" | "origin">) => Promise<string | null> {
  const supervisors = new Map<string, Promise<string | undefined>>();
  const plansOf = new Map<string, Promise<Item[]>>();

  const readSupervisor = async (store: string): Promise<string | undefined> => {
    const state = await readPlanState(store);
    const brainstorm = state === null ? null : findBrainstorm(state.brainstormRepo);
    if (brainstorm === null) return undefined;
    const plans = plansOf.get(brainstorm.repo) ?? brainstorm.logs.plan.state();
    plansOf.set(brainstorm.repo, plans);
    const plan = planOfStore(await plans, store);
    return plan && supervisorOf(plan);
  };

  return async ({ plan: store, origin }) => {
    if (store === null) return origin;
    const supervisor = supervisors.get(store) ?? readSupervisor(store);
    supervisors.set(store, supervisor);
    return (await supervisor) ?? origin;
  };
}
