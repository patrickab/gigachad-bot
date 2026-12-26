/**
 * Where a task's coder sits in the message pools: its pool, its address and its partner's (contract coder-build).
 * - The one place that decides who the partner is: the orchestrator of the task's wave, else the pool's supervisor
 * - A wave's task sits under its key, so its seat exists before the task has started
 * Works with `agents/messages.ts` (the names) and `wave-store.ts` (the wave of a started task).
 */
import type { PostAddress } from "harness-bridge/message-pools";
import { poolName, postAddress } from "../agents/messages.ts";
import { FactoryError } from "../base/util.ts";
import type { TaskRecord } from "../task/tasks.ts";
import type { WaveFold } from "./wave-record.ts";
import { readWave } from "./wave-store.ts";

export interface CoderSeat {
  pool: string;
  post: PostAddress;
  /** The address of the coder's partner. */
  partner: PostAddress;
}

/** Of a task of `fold`, started or not. */
export function waveCoderSeat(fold: WaveFold, key: string): CoderSeat {
  const wave = fold.id;
  const pool = poolName({ kind: "coder", wave, key });
  const hasOrchestrator = fold.goal !== undefined;
  const partner = hasOrchestrator ? postAddress({ role: "orchestrator", wave }) : postAddress({ role: "supervisor", pool });
  return { pool, post: postAddress({ role: "coder", wave, key }), partner };
}

/** Of a started task, lone or of a wave; null: its wave was removed. */
export async function coderSeat(record: Pick<TaskRecord, "id" | "wave">): Promise<CoderSeat | null> {
  if (record.wave === null) return loneCoderSeat(record.id);
  const fold = await foldOf(record.wave);
  if (fold === null) return null;
  const key = fold.tasks.find((task) => task.id === record.id)?.key;
  if (key === undefined) throw new FactoryError("failed", `wave ${fold.id} has no task ${record.id}, although the task's record names it`);
  return waveCoderSeat(fold, key);
}

export function loneCoderSeat(task: string): CoderSeat {
  const pool = poolName({ kind: "coder", task });
  return { pool, post: postAddress({ role: "coder", task }), partner: postAddress({ role: "supervisor", pool }) };
}

/** null: the wave was removed. */
async function foldOf(wave: string): Promise<WaveFold | null> {
  try {
    return (await readWave(wave)).fold;
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return null;
    throw error;
  }
}
