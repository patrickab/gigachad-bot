// Follows one thread's runs over the fork's `orchestration.subscribeThread` stream until a condition holds.
// One subscription per call: the snapshot (the stream's first value) seeds the runs, `run.created` / `run.updated`
// events replace them by id, and the stream is ended on the server as soon as the condition answers.
// No state outlives a call, so a run is found from its ids alone, also on another connection.
// The raw subscription and the fold of its values into runs are exported for groups that follow a thread themselves.
import { EngineError } from "harness-bridge";

import { translatingWireErrors } from "./errors";
import type { Wire } from "./wire";
import type { T3Run, T3ThreadStreamItem } from "./wireTypes";

const RUN_EVENT_TYPES: ReadonlySet<string> = new Set(["run.created", "run.updated"]);

/** Runs of one thread by run id, as they stand. */
export type ThreadRuns = ReadonlyMap<string, T3Run>;

/**
 * Resolves with the first value `answer` returns for the thread's runs as they change.
 * `answer` sees the runs after the snapshot and after every run event; `undefined` keeps waiting.
 */
export function watchThreadRuns<Answer>(
  wire: Wire,
  threadId: string,
  answer: (runs: ThreadRuns) => Answer | undefined,
): Promise<Answer> {
  return translatingWireErrors(followUntilAnswered(wire, threadId, answer));
}

async function followUntilAnswered<Answer>(
  wire: Wire,
  threadId: string,
  answer: (runs: ThreadRuns) => Answer | undefined,
): Promise<Answer> {
  const runs = new Map<string, T3Run>();
  for await (const item of subscribeThread(wire, threadId)) {
    const isRunsChanged = applyToRuns(runs, item);
    if (!isRunsChanged) continue;
    const result = answer(runs);
    if (result !== undefined) return result;
  }
  throw new EngineError("unavailable", `The fork ended the subscription of thread ${threadId}`);
}

/**
 * The thread's `orchestration.subscribeThread` stream: a snapshot first, then events, text deltas and more.
 * Fails with `WireError`; ending the iteration ends the subscription on the server.
 */
export function subscribeThread(wire: Wire, threadId: string): AsyncIterable<T3ThreadStreamItem> {
  return wire.stream<T3ThreadStreamItem>("orchestration.subscribeThread", { threadId });
}

/** Applies a stream value to `runs` (a snapshot replaces them all); answers whether it changed them. */
export function applyToRuns(runs: Map<string, T3Run>, item: T3ThreadStreamItem): boolean {
  if (item.kind === "snapshot") {
    runs.clear();
    for (const run of item.projection.runs) runs.set(run.id, run);
    return true;
  }
  if (item.kind === "event" && RUN_EVENT_TYPES.has(item.event.type)) {
    const run = item.event.payload as T3Run;
    runs.set(run.id, run);
    return true;
  }
  return false;
}
