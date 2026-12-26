/**
 * Who is in the message pools of the coders (contract coder-pools): a task's coder, a documenter included, and its partner,
 * the orchestrator of its wave or its supervisor. Computed at each call from the task, its wave and its session.
 * - Pool, addresses and partner come from `wave/coder-seat.ts`, so this kind and whoever sends agree
 * - The coder ends with its wave, with a done, dropped or deleted task of a wave, and with a deleted lone task. Such a pool
 *   has no members and gives no seat, yet its supervisor stays reachable there: the coder's last message must not go back
 * - Nobody is left in the pool of a removed task or wave
 * - A supervisor has a seat for every lone task it ever started, so those seats come from the task records alone: no
 *   session log is read for them
 * - Whatever cannot be read rejects; only what was removed counts as gone
 * Consumes `plan-supervisors.ts` (who a session is, who supervises). Provides `coderKind` to `message-kinds.ts`.
 */
import type { Address, PoolMember, Seat, Standing } from "harness-bridge/message-pools";
import { parsePool, parsePost, type PoolKind, type PoolRef } from "../agents/messages.ts";
import type { State, TaskRole } from "../answers.ts";
import { short } from "../base/util.ts";
import { lastFactoryState } from "../task/session-inbox.ts";
import { isFinal } from "../task/state.ts";
import { indexedTasks, readStoredTask, type TaskRecord } from "../task/tasks.ts";
import { coderSeat, loneCoderSeat, waveCoderSeat, type CoderSeat } from "../wave/coder-seat.ts";
import { waveFinal, type FoldedTask, type WaveFold } from "../wave/wave-record.ts";
import { listWaves, readWave } from "../wave/wave-store.ts";
import { seatHolder, supervisorIn, unlessRemoved, waveSupervisorLookup } from "./plan-supervisors.ts";

type CoderRef = Extract<PoolRef, { kind: "coder" }>;
type PartnerRole = "orchestrator" | "supervisor";

/** A coder with its pool. */
interface Coder {
  seat: CoderSeat;
  /** The task as its partner knows it: its key in the wave, a lone one's short id. */
  label: string;
  title: string;
  role: TaskRole;
  state: State | "pending";
  /** It takes no further turn, whatever is sent to it. */
  hasEnded: boolean;
  isPartnerMember: boolean;
}

const UNKNOWN: Standing = { state: "unknown" };
const MEMBER: Standing = { state: "member" };

/** `running` until the started task recorded its first state. */
async function stateOf({ sessionDir, sessionId }: TaskRecord): Promise<State> {
  return (await lastFactoryState(sessionDir, sessionId))?.state ?? "running";
}

const partnerRole = (seat: CoderSeat): PartnerRole => (parsePost(seat.partner)?.role === "orchestrator" ? "orchestrator" : "supervisor");

async function waveCoder(wave: WaveFold, task: FoldedTask): Promise<Coder> {
  const seat = waveCoderSeat(wave, task.key);
  const record = task.started ? await readStoredTask(task.id) : null;
  const state = record === null ? "pending" : await stateOf(record);
  const isDeleted = task.started && record === null;
  const isWaveFinal = waveFinal(wave.stage);
  return {
    seat,
    label: task.key,
    title: task.title,
    role: task.role ?? "coder",
    state,
    hasEnded: isWaveFinal || isDeleted || task.dropped === true || state === "done",
    isPartnerMember: partnerRole(seat) === "supervisor" || !isWaveFinal,
  };
}

/** null: the task was removed. */
async function loneCoder(taskId: string): Promise<Coder | null> {
  const record = await readStoredTask(taskId);
  const seat = record && (await coderSeat(record));
  if (record === null || seat === null) return null;
  return { seat, label: short(record.id), title: record.title, role: record.role ?? "coder", state: await stateOf(record), hasEnded: false, isPartnerMember: true };
}

/** The coder of the pool, "removed" with its task or wave, null when its wave never had such a task. */
async function coderOf(ref: CoderRef): Promise<Coder | "removed" | null> {
  if ("task" in ref) return (await loneCoder(ref.task)) ?? "removed";
  const wave = (await unlessRemoved(readWave(ref.wave)))?.fold;
  if (wave === undefined) return "removed";
  const task = wave.tasks.find(({ key }) => key === ref.key);
  return task === undefined ? null : waveCoder(wave, task);
}

function seatIn(seat: CoderSeat, label: string, address: Address): Seat {
  return { pool: { name: seat.pool, purpose: `The coder of task ${label} and its ${partnerRole(seat)}` }, address };
}

/** The seats of the wave's orchestrator or supervisor, whichever `role` names: none when the coders' partner is the other. */
async function partnerSeats(wave: WaveFold, role: PartnerRole): Promise<Seat[]> {
  const tasks = wave.tasks.filter((task) => partnerRole(waveCoderSeat(wave, task.key)) === role);
  const coders = await Promise.all(tasks.map((task) => waveCoder(wave, task)));
  return coders.filter((coder) => !coder.hasEnded).map(({ seat, label }) => seatIn(seat, label, seat.partner));
}

async function coderSeats(record: TaskRecord): Promise<Seat[]> {
  const seat = await coderSeat(record);
  const ref = seat && parsePool(seat.pool);
  const coder = ref?.kind === "coder" ? await coderOf(ref) : null;
  if (coder === null || coder === "removed" || coder.hasEnded) return [];
  return [seatIn(coder.seat, coder.label, coder.seat.post)];
}

async function supervisorSeats(session: string): Promise<Seat[]> {
  const waves = (await listWaves({ scope: "open" })).map((wave) => wave.fold);
  const supervisorOfWave = waveSupervisorLookup();
  const supervisors = await Promise.all(waves.map(supervisorOfWave));
  const supervisedWaves = waves.filter((_, index) => supervisors[index] === session);
  const waveSeats = await Promise.all(supervisedWaves.map((wave) => partnerSeats(wave, "supervisor")));

  const ownLoneTasks = (await indexedTasks()).filter((task) => task.wave === null && task.origin === session);
  const loneSeats = ownLoneTasks.map((task) => {
    const seat = loneCoderSeat(task.id);
    return seatIn(seat, short(task.id), seat.partner);
  });
  return [...waveSeats.flat(), ...loneSeats];
}

async function partnerMember({ pool, partner }: CoderSeat, isAboveViewer: boolean): Promise<PoolMember> {
  if (parsePost(partner)?.role === "orchestrator") {
    return {
      address: partner,
      name: "orchestrator",
      role: "Plans the wave's tasks and answers for its contracts. Ask it for a decision your request and contracts do not settle, and tell it what another task has to know: it passes that on",
      isAboveViewer,
    };
  }
  const session = await supervisorIn(pool);
  return {
    address: partner,
    name: "supervisor",
    role: "Answers for the owner. Ask it for a decision your request and contracts do not settle, and tell it of a requirement that has to change",
    detail: session === null ? "no session supervises the task now: the owner answers through the app" : `session ${session}`,
    isAboveViewer,
  };
}

const CODER_ROLES: Record<TaskRole, string> = {
  coder: "Builds this task",
  documenter: "Writes this task's documents",
};

function coderMember({ seat, label, title, role, state }: Coder): PoolMember {
  return {
    address: seat.post,
    name: label,
    role: `${CODER_ROLES[role]}. Answer its questions, a paused one waits for that, and tell it what changed for its task. It reads a message while it works or once it starts; one to a finished task sets it to work again`,
    detail: `${title} (${state})`,
    isAboveViewer: false,
    ...(state !== "pending" && isFinal(state) && { isListedOnQueryOnly: true }),
  };
}

export const coderKind: PoolKind = {
  name: "coder",

  async seatsOf(session) {
    const holder = await seatHolder(session);
    switch (holder?.role) {
      case "coder":
        return coderSeats(holder.task);
      case "supervisor":
        return supervisorSeats(session);
      case "orchestrator": {
        const wave = (await unlessRemoved(readWave(holder.wave)))?.fold;
        return wave === undefined ? [] : partnerSeats(wave, "orchestrator");
      }
      default:
        return [];
    }
  },

  async members(pool, viewer) {
    const ref = parsePool(pool);
    const coder = ref?.kind === "coder" ? await coderOf(ref) : null;
    if (coder === null || coder === "removed" || coder.hasEnded) return [];
    const isCoderViewing = viewer === coder.seat.post;
    return [await partnerMember(coder.seat, isCoderViewing), coderMember(coder)];
  },

  async standing(pool, address) {
    const ref = parsePool(pool);
    if (ref?.kind !== "coder") return UNKNOWN;
    const coder = await coderOf(ref);
    if (coder === null) return UNKNOWN;
    if (coder === "removed") return parsePost(address)?.role === "coder" ? { state: "ended", inCharge: null } : UNKNOWN;

    const { seat, hasEnded, isPartnerMember } = coder;
    if (address === seat.partner) return isPartnerMember ? MEMBER : { state: "ended", inCharge: null };
    if (address !== seat.post) return UNKNOWN;
    return hasEnded ? { state: "ended", inCharge: isPartnerMember ? seat.partner : null } : MEMBER;
  },
};
