/**
 * Who is in the factory's message pools `repository`, `plan` and `orchestrator` (contracts factory-pools, pool-inboxes
 * and pools-build), computed at each call from the plans, the links between goals and the waves: nothing is stored.
 * - Whatever cannot be read rejects; only what was removed counts as gone
 * - Wave ids are unique on the machine, ids of plans and goals in one brainstorm only. So the brainstorm of a `plan` pool
 *   is that of the wave asking or asked about, never found from the pool's name
 * - The pool of an ended wave has no members, yet its supervisor stays reachable there: the wave's last message to it
 *   must not go back
 * - A replaced orchestrator thread has no seat; a thread its session does not name yet has just started and has one
 * - `onStored` holds up every later message of the machine: it records, and never posts or asks the pools
 * Consumes `plan-supervisors.ts` (who supervises, which plans are live), `wave/wave-links.ts` (chains of links) and
 * `wave/wave-questions.ts`. Provides `MESSAGE_KINDS` to the tool server's process and `supervisorIn` to the delivery.
 */
import type { SessionId } from "harness-bridge";
import type { Address, PoolMember, PoolMessage, Seat, Standing } from "harness-bridge/message-pools";
import type { Item } from "memory-store";
import { sessionThreads } from "../agents/agent-runs.ts";
import { messageData, parsePool, parsePost, poolName, postAddress, type PoolKind } from "../agents/messages.ts";
import { readThreadRecord } from "../agents/tool-server.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { FactoryError } from "../base/util.ts";
import { readStoredTask } from "../task/tasks.ts";
import type { LinkChains } from "../wave-graph/goal-links.ts";
import { orchestratorHome } from "../wave/orchestrator.ts";
import { openWaveChains } from "../wave/wave-links.ts";
import { recordOrchestratorAnswer, recordOrchestratorQuestion } from "../wave/wave-questions.ts";
import { waveFinal, type WaveFold } from "../wave/wave-record.ts";
import { listWaves, readWave } from "../wave/wave-store.ts";
import { findBrainstorm, openedBrainstorms, requireBrainstorm, sessionsOf, type Brainstorm } from "./brainstorm.ts";
import { readPlanState } from "./plan-state.ts";
import { livePlans, planOfStore, supervisedPlans, supervisorOf, waveSupervisorLookup } from "./plan-supervisors.ts";
import { readPlannerRun } from "./planner.ts";

type PlanWave = WaveFold & { plan: string };

/** What a session is for the pools; null: an agent without a seat. */
type SeatHolder = { role: "supervisor" } | { role: "orchestrator"; wave: string } | { role: "planner"; repo: string } | null;

/** The records and open waves of the brainstorm a wave belongs to. */
type WaveSurroundings = { plans: readonly Item[]; specifications: readonly Item[]; openWaves: readonly PlanWave[] };

const UNKNOWN: Standing = { state: "unknown" };
const MEMBER: Standing = { state: "member" };

const isOfPlan = (wave: WaveFold): wave is PlanWave => wave.plan !== null;
const hasOrchestrator = (wave: WaveFold): wave is PlanWave => isOfPlan(wave) && wave.goal !== undefined;
const orchestratorAddress = (wave: string) => postAddress({ role: "orchestrator", wave });
const supervisorAddress = (pool: string) => postAddress({ role: "supervisor", pool });

/** What `read` answers, null when what it names was removed. */
async function unlessRemoved<T>(read: Promise<T>): Promise<T | null> {
  try {
    return await read;
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return null;
    throw error;
  }
}

/** The wave `id` when it has an orchestrator, ended or not; null for any other. */
async function orchestratedWave(id: string): Promise<PlanWave | null> {
  const wave = (await unlessRemoved(readWave(id)))?.fold;
  return wave !== undefined && hasOrchestrator(wave) ? wave : null;
}

/** The waves of plans that are neither merged nor cancelled, of every repository, oldest first. */
async function openPlanWaves(): Promise<PlanWave[]> {
  const folds = (await listWaves({ scope: "open" })).map((wave) => wave.fold);
  return folds.filter(isOfPlan).filter((wave) => !waveFinal(wave.stage));
}

async function seatHolder(session: SessionId): Promise<SeatHolder> {
  const thread = await readThreadRecord(session);
  if (thread === null) return { role: "supervisor" };

  const { role, values } = thread;
  const wave = values[AGENT_VALUE.orchestratorWave];
  if (role === "orchestrator" && wave !== undefined) {
    const { dir, sessionId } = orchestratorHome(wave);
    const threads = await sessionThreads({ dir, id: sessionId });
    const isReplaced = threads.includes(session) && threads.at(-1) !== session;
    return isReplaced ? null : { role, wave };
  }
  const repo = values[AGENT_VALUE.plannerRepo];
  if (role === "planner" && repo !== undefined) {
    const run = await readPlannerRun(repo);
    const isCurrentRun = run?.id === values[AGENT_VALUE.plannerRun] && run?.endedAt === null;
    return isCurrentRun ? { role, repo } : null;
  }
  return null;
}

/** The session that supervises in the private pool `pool` now, null when nobody does. Rejects when it cannot be found out. */
export async function supervisorIn(pool: string): Promise<string | null> {
  const ref = parsePool(pool);
  if (ref !== null && "task" in ref) return (await readStoredTask(ref.task))?.origin ?? null;
  if (ref === null || !("wave" in ref)) throw new FactoryError("invalid", `${pool} is no private pool: expected orchestrator/<wave>, coder/<wave>/<key> or coder/<task>`);
  const wave = (await unlessRemoved(readWave(ref.wave)))?.fold;
  return wave === undefined ? null : waveSupervisorLookup()(wave);
}

// The repository pool

/** Every brainstorm opened on this machine, and those of open waves: one an older release opened last may have no other trace. */
async function knownBrainstorms(): Promise<Brainstorm[]> {
  const stores = new Set((await openPlanWaves()).map((wave) => wave.plan));
  const states = await Promise.all([...stores].map(readPlanState));
  const waveBrainstorms = states.flatMap((state) => (state === null ? [] : (findBrainstorm(state.brainstormRepo) ?? [])));
  return [...new Set([...(await openedBrainstorms()), ...waveBrainstorms])];
}

const repositorySeat = (repo: string, address: Address): Seat => ({
  pool: { name: poolName({ kind: "repository", repo }), purpose: `The supervisors of the live plans of ${repo} and its planner settle what concerns several plans` },
  address,
});

const plannerMember = (repo: string): PoolMember => ({
  address: postAddress({ role: "planner", repo }),
  name: "planner",
  role: "Sets the links between the goals of the open plans. Write to it when a link or a move of a goal it made is wrong, or to wish for one. It reads its messages at its next run; a message starts none, so never wait for its answer",
  isAboveViewer: false,
});

function planSupervisorMember(session: string, plans: readonly Item[]): PoolMember {
  const names = plans.map((plan) => String(plan.plan_name)).join(", ");
  return {
    address: postAddress({ role: "supervisor", session }),
    name: `supervisor of ${names}`,
    role: `Supervises ${names}. Contact it when your work changes what these plans build on, needs a change of their goals, or competes with them for the same code`,
    detail: `plan records: ${plans.map((plan) => plan.id).join(", ")}`,
    isAboveViewer: false,
  };
}

const repositoryKind: PoolKind = {
  name: "repository",

  async seatsOf(session) {
    const holder = await seatHolder(session);
    if (holder?.role === "planner") return [repositorySeat(holder.repo, postAddress(holder))];
    if (holder?.role !== "supervisor") return [];
    const seats = (await knownBrainstorms()).map(async (brainstorm) => {
      const live = await livePlans(brainstorm, await supervisedPlans(brainstorm, session));
      return live.length === 0 ? [] : [repositorySeat(brainstorm.repo, postAddress({ role: "supervisor", session }))];
    });
    return (await Promise.all(seats)).flat();
  },

  async members(pool) {
    const ref = parsePool(pool);
    const brainstorm = ref?.kind === "repository" ? findBrainstorm(ref.repo) : null;
    if (brainstorm === null) return [];
    const live = await livePlans(brainstorm, await brainstorm.logs.plan.state());
    const plansBySession = Map.groupBy(live, supervisorOf);
    const supervisors = [...plansBySession].flatMap(([session, plans]) => (session === undefined ? [] : [planSupervisorMember(session, plans)]));
    return [plannerMember(brainstorm.repo), ...supervisors];
  },

  async standing(pool, address) {
    const ref = parsePool(pool);
    const post = parsePost(address);
    const brainstorm = ref?.kind === "repository" ? findBrainstorm(ref.repo) : null;
    if (brainstorm === null || post === null) return UNKNOWN;
    if (post.role === "planner") return post.repo === brainstorm.repo ? MEMBER : UNKNOWN;
    if (post.role !== "supervisor" || !("session" in post)) return UNKNOWN;

    const { session } = post;
    const plans: Item[] = await brainstorm.logs.plan.state();
    const ownPlans = plans.filter((plan) => sessionsOf(plan).includes(session));
    if (ownPlans.length === 0) return UNKNOWN;
    const supervisors = (await livePlans(brainstorm, ownPlans)).flatMap((plan) => supervisorOf(plan) ?? []);
    if (supervisors.includes(session)) return MEMBER;
    const [successor] = supervisors;
    return { state: "ended", inCharge: successor === undefined ? null : postAddress({ role: "supervisor", session: successor }) };
  },
};

// The plan pools

/** Null for a wave without an orchestrator, an ended one, and one whose plan store is gone. */
async function surroundingsOf(waveId: string): Promise<WaveSurroundings | null> {
  const wave = await orchestratedWave(waveId);
  if (wave === null || waveFinal(wave.stage)) return null;
  const plan = await readPlanState(wave.plan);
  if (plan === null) return null;

  const { logs } = requireBrainstorm(plan.brainstormRepo);
  const [plans, specifications, waves] = await Promise.all([logs.plan.state(), logs.specification.state(), openPlanWaves()]);
  const stores = [...new Set(waves.map((each) => each.plan))];
  const states = await Promise.all(stores.map(readPlanState));
  const ownStores = new Set(stores.filter((_, index) => states[index]?.brainstormRepo === plan.brainstormRepo));
  return { plans, specifications, openWaves: waves.filter((each) => ownStores.has(each.plan)) };
}

/** The open waves in the pool of the plan record `planId`: those of the plan, then those linked with them. */
function wavesInPool({ plans, specifications, openWaves }: WaveSurroundings, planId: string): PlanWave[] {
  const isOwn = (wave: PlanWave): boolean => planOfStore(plans, wave.plan)?.id === planId;
  const ownWaves = openWaves.filter(isOwn);
  const { upstreamIds, downstreamIds } = openWaveChains(ownWaves.map((wave) => wave.id), openWaves, specifications);
  const linkedWaves = openWaves.filter((wave) => !isOwn(wave) && (upstreamIds.has(wave.id) || downstreamIds.has(wave.id)));
  return [...ownWaves, ...linkedWaves].filter(hasOrchestrator);
}

/** The plan records whose pools the wave is in: its own first, then those of the waves linked with it. */
function plansAround({ plans, specifications, openWaves }: WaveSurroundings, waveId: string): Item[] {
  const { upstreamIds, downstreamIds } = openWaveChains([waveId], openWaves, specifications);
  const ownWaves = openWaves.filter((wave) => wave.id === waveId);
  const linkedWaves = openWaves.filter((wave) => upstreamIds.has(wave.id) || downstreamIds.has(wave.id));
  return [...new Set([...ownWaves, ...linkedWaves].flatMap((wave) => planOfStore(plans, wave.plan) ?? []))];
}

/** When the orchestrator of `viewer` contacts the one of `wave`; `chains`: the viewer's. */
function orchestratorRole({ upstreamIds, downstreamIds }: LinkChains, wave: PlanWave, viewer: string): string {
  if (wave.id === viewer) return "You";
  if (upstreamIds.has(wave.id)) return "Builds what your wave waits for: ask it about the interfaces you build on, and tell it early what you need of them";
  if (downstreamIds.has(wave.id)) return "Its wave waits for yours: tell it before you change an interface or a contract it builds on";
  return "Builds beside your wave: settle shared files, interfaces and timing with it";
}

/** The orchestrator that took over a goal of the ended `wave`, null when none did. */
async function orchestratorAfter(wave: PlanWave): Promise<Address | null> {
  const goalIds = new Set(wave.specifications);
  const successor = (await openPlanWaves()).findLast((other) => other.plan === wave.plan && hasOrchestrator(other) && other.specifications?.some((id) => goalIds.has(id)));
  return successor === undefined ? null : orchestratorAddress(successor.id);
}

const planKind: PoolKind = {
  name: "plan",

  async seatsOf(session) {
    const holder = await seatHolder(session);
    if (holder?.role !== "orchestrator") return [];
    const surroundings = await surroundingsOf(holder.wave);
    if (surroundings === null) return [];
    return plansAround(surroundings, holder.wave).map((plan) => ({
      pool: { name: poolName({ kind: "plan", plan: plan.id }), purpose: `The orchestrators of plan ${String(plan.plan_name)} and of the waves linked with it settle interfaces, shared files and timing` },
      address: orchestratorAddress(holder.wave),
    }));
  },

  async members(pool, viewer) {
    const ref = parsePool(pool);
    const post = parsePost(viewer);
    if (ref?.kind !== "plan" || post?.role !== "orchestrator") return [];
    const surroundings = await surroundingsOf(post.wave);
    if (surroundings === null) return [];
    const chains = openWaveChains([post.wave], surroundings.openWaves, surroundings.specifications);
    return wavesInPool(surroundings, ref.plan).map((wave) => ({
      address: orchestratorAddress(wave.id),
      name: wave.tag,
      role: orchestratorRole(chains, wave, post.wave),
      detail: `${wave.title} (${wave.stage}, ${wave.repo})`,
      isAboveViewer: false,
    }));
  },

  async standing(pool, address) {
    const ref = parsePool(pool);
    const post = parsePost(address);
    if (ref?.kind !== "plan" || post?.role !== "orchestrator") return UNKNOWN;
    const wave = await orchestratedWave(post.wave);
    if (wave === null) return UNKNOWN;
    if (waveFinal(wave.stage)) return { state: "ended", inCharge: await orchestratorAfter(wave) };
    const surroundings = await surroundingsOf(wave.id);
    const isInPool = surroundings !== null && wavesInPool(surroundings, ref.plan).some((member) => member.id === wave.id);
    return isInPool ? MEMBER : UNKNOWN;
  },
};

// The orchestrator's own pool

const orchestratorSeat = (wave: PlanWave, address: Address): Seat => ({
  pool: { name: poolName({ kind: "orchestrator", wave: wave.id }), purpose: `The orchestrator of wave ${wave.tag} and its supervisor` },
  address,
});

const orchestratorKind: PoolKind = {
  name: "orchestrator",

  async seatsOf(session) {
    const holder = await seatHolder(session);
    if (holder?.role === "orchestrator") {
      const wave = await orchestratedWave(holder.wave);
      return wave === null || waveFinal(wave.stage) ? [] : [orchestratorSeat(wave, orchestratorAddress(wave.id))];
    }
    if (holder?.role !== "supervisor") return [];
    const waves = (await openPlanWaves()).filter(hasOrchestrator);
    const supervisorOfWave = waveSupervisorLookup();
    const supervisors = await Promise.all(waves.map(supervisorOfWave));
    const supervisedWaves = waves.filter((_, index) => supervisors[index] === session);
    return supervisedWaves.map((wave) => orchestratorSeat(wave, supervisorAddress(poolName({ kind: "orchestrator", wave: wave.id }))));
  },

  async members(pool, viewer) {
    const ref = parsePool(pool);
    const wave = ref?.kind === "orchestrator" ? await orchestratedWave(ref.wave) : null;
    if (wave === null || waveFinal(wave.stage)) return [];
    const isOrchestratorViewing = viewer === orchestratorAddress(wave.id);
    const session = await supervisorIn(pool);
    return [
      {
        address: supervisorAddress(pool),
        name: "supervisor",
        role: "Answers for the owner. Ask it for a decision your goal and contracts do not settle, and tell it of a requirement that has to change",
        detail: session === null ? "no session supervises the wave now: the owner answers through the app" : `session ${session}`,
        isAboveViewer: isOrchestratorViewing,
      },
      {
        address: orchestratorAddress(wave.id),
        name: wave.tag,
        role: "Plans the wave's tasks and steers its coders. Tell it what changed for the wave and answer its questions; a question wakes it, a plain message waits for its next turn",
        detail: `${wave.title} (${wave.stage})`,
        isAboveViewer: false,
      },
    ];
  },

  async standing(pool, address) {
    const ref = parsePool(pool);
    const wave = ref?.kind === "orchestrator" ? await orchestratedWave(ref.wave) : null;
    if (wave === null) return UNKNOWN;
    if (address === supervisorAddress(pool)) return MEMBER;
    if (address !== orchestratorAddress(wave.id)) return UNKNOWN;
    return waveFinal(wave.stage) ? { state: "ended", inCharge: await orchestratorAfter(wave) } : MEMBER;
  },

  async onStored(message) {
    const ref = parsePool(message.pool);
    if (ref?.kind !== "orchestrator") return;
    // A wave removed meanwhile has nothing left to record.
    await unlessRemoved(recordInWave(ref.wave, message));
  },
};

/** Records what `message` of the wave's own pool changes about its orchestrator's questions; other messages change nothing. */
async function recordInWave(wave: string, message: PoolMessage): Promise<void> {
  const orchestrator = orchestratorAddress(wave);
  const { ask, author } = messageData(message);
  if (message.kind === "question" && message.from === orchestrator) {
    const { id, text, default: fallback } = message;
    return recordOrchestratorQuestion(wave, { id, text, default: fallback, ...(ask && { ask }) });
  }
  if (message.to !== orchestrator) return;
  if (message.kind === "answer") return recordOrchestratorAnswer(wave, message.question);
  if (message.kind === "returned") return recordOrchestratorAnswer(wave, message.original);
  // What a person says answers a question from before the pools, which no pool message can name.
  if (message.kind === "message" && author !== undefined) return recordOrchestratorAnswer(wave, null);
}

/** Every kind of pool of the factory, in the order an agent's pools are listed. */
export const MESSAGE_KINDS: readonly PoolKind[] = [orchestratorKind, planKind, repositoryKind];
