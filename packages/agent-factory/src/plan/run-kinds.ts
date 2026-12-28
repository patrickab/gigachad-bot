/**
 * Who is in the message pools of agents that live for one run: `wave/<wave>`, where the reviewers, coders and the
 * orchestrator of a wave reach each other without a detour, and `architect/<plan store>`, a plan's architect and its supervisor.
 * - A reviewer and an architect are addressed by their thread: the tool server pushes a message into the running turn
 * - They are members while their thread runs a turn, and reached in it only (`isReachedInTurnOnly`): a message to a
 *   finished one goes back, as it would start a turn whose result nobody reads
 * - A coder keeps the address of its own pool, so its runner fetches these messages too. Its orchestrator is reached there,
 *   and is listed here to reviewers alone
 * - A coder is a member until its task is final or dropped: only its partner sets a finished task to work again. One that
 *   waits, is blocked or is under review reads a message with its next run, which its state tells the sender
 * Consumes `plan-supervisors.ts` (who a session is), the launch records of the agents and the engine (what runs).
 * Provides `waveKind` and `architectKind` to `message-kinds.ts`.
 */
import { EngineError, type SessionId } from "harness-bridge";
import type { Address, PoolMember, Seat, Standing } from "harness-bridge/message-pools";
import { readAgentRecords, sessionRecords, sessionThread, type AgentCaller } from "../agents/agent-runs.ts";
import { parsePool, parsePost, poolName, postAddress, type PoolKind } from "../agents/messages.ts";
import { readThreadRecord } from "../agents/tool-server.ts";
import type { AgentRole } from "../agents/agent-roles.ts";
import type { State } from "../answers.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { connectEngine } from "../base/engine.ts";
import { FactoryError } from "../base/util.ts";
import { lastFactoryState } from "../task/session-inbox.ts";
import { isFinal } from "../task/state.ts";
import { readStoredTask } from "../task/tasks.ts";
import { waveCoderSeat } from "../wave/coder-seat.ts";
import { waveFinal, type FoldedTask, type WaveFold } from "../wave/wave-record.ts";
import { readWave } from "../wave/wave-store.ts";
import { openedBrainstorms } from "./brainstorm.ts";
import { livePlans, seatHolder, supervisedPlans, supervisorIn, unlessRemoved } from "./plan-supervisors.ts";

type IsRunning = (thread: SessionId) => Promise<boolean>;

const UNKNOWN: Standing = { state: "unknown" };
const MEMBER: Standing = { state: "member" };
const RUNNING_MEMBER: Standing = { state: "member", isReachedInTurnOnly: true };
const ENDED: Standing = { state: "ended", inCharge: null };

/** Whether the thread runs a turn; a deleted one runs none. Rejects when the engine does not say. */
async function isThreadRunning(thread: SessionId): Promise<boolean> {
  const engine = await connectEngine(() => {});
  if (engine === null) throw new FactoryError("failed", "the engine cannot be reached, so whether an agent still works is unknown");
  try {
    return (await engine.getSession(thread)).status === "running";
  } catch (error) {
    if (error instanceof EngineError && error.code === "not_found") return false;
    throw error;
  }
}

/** The threads of `role` that `caller` launched and that run a turn now. */
async function runningThreads(caller: AgentCaller, role: AgentRole, isRunning: IsRunning): Promise<SessionId[]> {
  const records = sessionRecords((await readAgentRecords(caller)).filter((record) => record.role === role));
  const threads = (await Promise.all(records.map(({ session }) => sessionThread(session)))).filter((thread) => thread !== null);
  const areRunning = await Promise.all(threads.map(isRunning));
  return threads.filter((_, index) => areRunning[index]);
}

// The wave pools

const waveSeat = (wave: WaveFold, address: Address): Seat => ({
  pool: { name: poolName({ kind: "wave", wave: wave.id }), purpose: `The coders and reviewers of wave ${wave.tag} settle what touches each other's work` },
  address,
});

const orchestratorOf = (wave: WaveFold): Address | null => (wave.goal === undefined ? null : postAddress({ role: "orchestrator", wave: wave.id }));

async function openWave(id: string): Promise<WaveFold | null> {
  const wave = (await unlessRemoved(readWave(id)))?.fold;
  return wave === undefined || waveFinal(wave.stage) ? null : wave;
}

/** The state of a task whose coder still reads messages; null once the task is final, dropped or removed. */
async function openTaskState(task: FoldedTask): Promise<State | "pending" | null> {
  if (task.dropped === true) return null;
  if (!task.started) return "pending";
  const record = await readStoredTask(task.id);
  if (record === null) return null;
  const state = (await lastFactoryState(record.sessionDir, record.sessionId))?.state ?? "running";
  return isFinal(state) ? null : state;
}

async function coderMembers(wave: WaveFold): Promise<PoolMember[]> {
  const tasks = await Promise.all(wave.tasks.map(async (task) => ({ task, state: await openTaskState(task) })));
  return tasks
    .filter(({ state }) => state !== null)
    .map(({ task, state }) => ({
      address: waveCoderSeat(wave, task.key).post,
      name: task.key,
      role: "Works on this task beside yours. Settle a shared file, name or interface with it. What changes a task's goal or a contract goes to the orchestrator",
      detail: `${task.title} (${state})`,
      isAboveViewer: false,
    }));
}

async function reviewerMember(wave: WaveFold, thread: SessionId): Promise<PoolMember> {
  const taskId = (await readThreadRecord(thread))?.values[AGENT_VALUE.reviewTask];
  const key = wave.tasks.find((task) => task.id === taskId)?.key;
  return {
    address: thread,
    name: key === undefined ? "reviewer" : `reviewer of ${key}`,
    role: "Reviews now. Tell it a fact its diff does not show; it judges for itself, and its findings come with its verdict",
    isAboveViewer: false,
  };
}

const orchestratorMember = (address: Address): PoolMember => ({
  address,
  name: "orchestrator",
  role: "Plans the wave's tasks and answers for its contracts. Ask it what a requirement or a contract means",
  isAboveViewer: false,
});

export const waveKindWith = (isRunning: IsRunning): PoolKind => ({
  name: "wave",

  async seatsOf(session) {
    const holder = await seatHolder(session);
    const waveId = holder?.role === "coder" ? holder.task.wave : holder?.role === "orchestrator" || holder?.role === "reviewer" ? holder.wave : null;
    const wave = waveId === null ? null : await openWave(waveId);
    if (wave === null) return [];
    if (holder?.role === "reviewer") return [waveSeat(wave, session)];
    if (holder?.role === "orchestrator") return [waveSeat(wave, postAddress(holder))];
    const task = wave.tasks.find(({ id }) => holder?.role === "coder" && id === holder.task.id);
    return task !== undefined && (await openTaskState(task)) !== null ? [waveSeat(wave, waveCoderSeat(wave, task.key).post)] : [];
  },

  async members(pool, viewer) {
    const ref = parsePool(pool);
    const wave = ref?.kind === "wave" ? await openWave(ref.wave) : null;
    if (wave === null) return [];
    const viewerRole = parsePost(viewer)?.role;
    const threads = await runningThreads({ kind: "wave", id: wave.id }, "reviewer", isRunning);
    const reviewers = await Promise.all(threads.map((thread) => reviewerMember(wave, thread)));
    const orchestrator = orchestratorOf(wave);
    const orchestrators = orchestrator === null ? [] : [orchestratorMember(orchestrator)];
    // Orchestrator and coders reach each other in the coders' own pools, where a question pauses the coder.
    if (viewerRole === "orchestrator") return [...orchestrators, ...reviewers];
    const isReviewerViewing = viewerRole === undefined;
    return [...(isReviewerViewing ? orchestrators : []), ...(await coderMembers(wave)), ...reviewers];
  },

  async standing(pool, address) {
    const ref = parsePool(pool);
    if (ref?.kind !== "wave") return UNKNOWN;
    const wave = await openWave(ref.wave);
    if (wave === null) return ENDED;
    const orchestrator = orchestratorOf(wave);
    if (address === orchestrator) return MEMBER;
    const ended: Standing = { state: "ended", inCharge: orchestrator };

    const post = parsePost(address);
    if (post?.role === "coder" && "key" in post) {
      const task = post.wave === wave.id ? wave.tasks.find(({ key }) => key === post.key) : undefined;
      if (task === undefined) return UNKNOWN;
      return (await openTaskState(task)) !== null ? MEMBER : ended;
    }
    if (post !== null) return UNKNOWN;

    const thread = address as SessionId;
    const isOwnReviewer = (await readThreadRecord(thread))?.values[AGENT_VALUE.reviewWave] === wave.id;
    if (!isOwnReviewer) return UNKNOWN;
    return (await isRunning(thread)) ? RUNNING_MEMBER : ended;
  },
});

// The architects' pools

const architectPool = (store: string): string => poolName({ kind: "architect", store });
const architectSupervisor = (store: string): Address => postAddress({ role: "supervisor", pool: architectPool(store) });
const architectSeat = (store: string, address: Address): Seat => ({
  pool: { name: architectPool(store), purpose: `The architect of plan ${store} and its supervisor` },
  address,
});

export const architectKindWith = (isRunning: IsRunning): PoolKind => {
  const architectsOf = (store: string) => runningThreads({ kind: "plan", id: store }, "architect", isRunning);

  return {
    name: "architect",

    async seatsOf(session) {
      const holder = await seatHolder(session);
      if (holder?.role === "architect") return [architectSeat(holder.store, session)];
      if (holder?.role !== "supervisor") return [];
      const plans = await Promise.all((await openedBrainstorms()).map(async (brainstorm) => livePlans(brainstorm, await supervisedPlans(brainstorm, session))));
      const stores = plans.flat().flatMap((plan) => plan.factory_plans as string[]);
      const architects = await Promise.all(stores.map(architectsOf));
      return stores.filter((_, index) => architects[index]!.length > 0).map((store) => architectSeat(store, architectSupervisor(store)));
    },

    async members(pool, viewer) {
      const ref = parsePool(pool);
      if (ref?.kind !== "architect") return [];
      const session = await supervisorIn(pool);
      const supervisor: PoolMember = {
        address: architectSupervisor(ref.store),
        name: "supervisor",
        role: "Answers for the owner. Tell it what the plan's goals leave open; go on with your default, your run does not wait",
        detail: session === null ? "no session supervises the plan now" : `session ${session}`,
        isAboveViewer: false,
      };
      const architects = (await architectsOf(ref.store)).map(
        (thread): PoolMember => ({ address: thread, name: `architect of ${ref.store}`, role: "Writes the contracts between the plan's goals. It reads a message while it works", isAboveViewer: false }),
      );
      return [supervisor, ...architects];
    },

    async standing(pool, address) {
      const ref = parsePool(pool);
      if (ref?.kind !== "architect") return UNKNOWN;
      if (address === architectSupervisor(ref.store)) return MEMBER;
      if (parsePost(address) !== null) return UNKNOWN;
      const thread = address as SessionId;
      const isOwnArchitect = (await readThreadRecord(thread))?.values[AGENT_VALUE.architectPlan] === ref.store;
      if (!isOwnArchitect) return UNKNOWN;
      return (await isRunning(thread)) ? RUNNING_MEMBER : ENDED;
    },
  };
};

export const waveKind = waveKindWith(isThreadRunning);
export const architectKind = architectKindWith(isThreadRunning);
