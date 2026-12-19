// Turn control on the t3 fork: starting a turn with its delivery (`send`, `steer`, `queue`) and `interrupt`.
// - Every operation reads the thread's runs first: an unknown thread rejects `not_found` there
// - The fork would queue a message sent while a run is active; the adapter decides instead: delivery `send`
//   rejects `conflict`, `steer` names the run in progress as its target, `queue` asks the fork to queue explicitly
// - A steer the fork receives before the run's provider turn started is parked by the fork as a queued run and
//   moved into the target run once it starts: the steer answers the target's turn either way
// - A turn started here is found by the message id chosen here
// - Reading the runs and dispatching are two calls: a turn started in between by another client makes the fork
//   queue this one; a target run that ended in between is told apart by reading the runs again
// - `interrupt` resolves once the run it stopped is no longer active; queued runs then start as the fork schedules
//   them
// - Held runs (see `mapping.ts`) never start for this engine and already answer `interrupted`: a turn started on a
//   session without an active run first cancels them on the fork, so they cannot run later behind the new one
// - Declares the capabilities it supports in `CAPABILITIES`; `engine.ts` assembles the engine's set from it
// Works with `engine.ts` (delegates here), `threadRuns.ts` (following runs), `mapping.ts` (run states, turn ids),
// `agentDefinition.ts` (output schema).
import { EngineError, type Capability, type Engine, type SessionId, type TurnId } from "harness-bridge";

import { outputSchemaDispatchFields } from "./agentDefinition";
import { translatingWireErrors, unsupported } from "./errors";
import { encodeTurnId, isRunActive, isRunHeld } from "./mapping";
import { watchThreadRuns } from "./threadRuns";
import type { Wire } from "./wire";
import type { T3Run, T3ThreadProjection } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["steer", "queue"]);

// `server` does not release the fork's held queues the way a UI source (`web`) does.
const COMMAND_ORIGIN = { createdBy: "user", creationSource: "server" } as const;

type SendInput = Parameters<Engine["send"]>[1];
type DispatchMode =
  | { type: "start_immediately" }
  | { type: "queue_after_active" }
  | { type: "steer_active"; targetRunId: string };

export async function send(wire: Wire, id: SessionId, input: SendInput): Promise<TurnId> {
  const schemaFields = outputSchemaDispatchFields(input.outputSchema);
  const text = messageTextOf(input);
  const runs = await runsOf(wire, id);
  const activeRun = runs.find(isRunActive);
  const dispatch = (dispatchMode: DispatchMode, messageId: string) =>
    dispatchMessage(wire, { ...schemaFields, threadId: id, messageId, text, dispatchMode });

  if (activeRun === undefined) {
    await cancelRuns(wire, id, runs.filter(isRunHeld));
    return startTurn(wire, id, (messageId) => dispatch({ type: "start_immediately" }, messageId));
  }
  switch (input.delivery ?? "send") {
    case "send":
      throw new EngineError("conflict", `Session ${id} is running turn ${activeRun.id}; steer or queue instead`);
    case "queue":
      return startTurn(wire, id, (messageId) => dispatch({ type: "queue_after_active" }, messageId));
    case "steer": {
      const target = runs.find(isRunInProgress);
      if (target === undefined) {
        throw new EngineError("conflict", `Session ${id} has only queued turns, none in progress to steer`);
      }
      await dispatch({ type: "steer_active", targetRunId: target.id }, crypto.randomUUID()).catch(async (error) => {
        if (await isRunStillActive(wire, id, target.id)) throw error;
        throw new EngineError("conflict", `Turn ${target.id} of session ${id} ended before the steer reached it`);
      });
      return encodeTurnId({ threadId: id, runId: target.id });
    }
  }
}

export async function interrupt(wire: Wire, id: SessionId): Promise<void> {
  const target = (await runsOf(wire, id)).find(isRunInProgress);
  if (target === undefined) return;
  const command = { type: "run.interrupt", commandId: crypto.randomUUID(), threadId: id, runId: target.id };
  try {
    await translatingWireErrors(wire.call("orchestration.dispatchCommand", command));
  } catch (error) {
    // The fork refuses a run that ended since it was read: nothing is left to interrupt.
    if (await isRunStillActive(wire, id, target.id)) throw error;
    return;
  }
  await watchThreadRuns(wire, id, (runs) => {
    const run = runs.get(target.id);
    return run !== undefined && isRunActive(run) ? undefined : true;
  });
}

async function cancelRuns(wire: Wire, threadId: SessionId, queuedRuns: T3Run[]): Promise<void> {
  for (const run of queuedRuns) {
    const command = { type: "queued-run.cancel", commandId: crypto.randomUUID(), threadId, runId: run.id };
    await translatingWireErrors(wire.call("orchestration.dispatchCommand", command));
  }
}

/** Dispatches a message with a fresh id and answers the turn of the run the fork made for it. */
async function startTurn(
  wire: Wire,
  threadId: SessionId,
  dispatch: (messageId: string) => Promise<unknown>,
): Promise<TurnId> {
  const messageId = crypto.randomUUID();
  await dispatch(messageId);
  const runId = await watchThreadRuns(wire, threadId, (runs) =>
    [...runs.values()].find((run) => run.userMessageId === messageId)?.id,
  );
  return encodeTurnId({ threadId, runId });
}

function dispatchMessage(
  wire: Wire,
  message: { threadId: string; messageId: string; text: string; dispatchMode: DispatchMode },
): Promise<unknown> {
  const isQueued = message.dispatchMode.type === "queue_after_active";
  return translatingWireErrors(
    wire.call("orchestration.dispatchCommand", {
      ...COMMAND_ORIGIN,
      ...message,
      type: "message.dispatch",
      commandId: crypto.randomUUID(),
      attachments: [],
      ...(isQueued ? { explicitQueue: true } : {}),
    }),
  );
}

async function runsOf(wire: Wire, threadId: SessionId): Promise<T3Run[]> {
  const projection = await translatingWireErrors(
    wire.call<T3ThreadProjection>("orchestration.getThreadProjection", { threadId, fields: ["runs"] }),
  );
  return projection.runs;
}

async function isRunStillActive(wire: Wire, threadId: SessionId, runId: string): Promise<boolean> {
  const runs = await runsOf(wire, threadId);
  return runs.some((run) => run.id === runId && isRunActive(run));
}

/** An active run that has left the queue: the one a steer joins and an interrupt stops. */
function isRunInProgress(run: T3Run): boolean {
  return isRunActive(run) && run.status !== "queued";
}

/** The message as the fork's text; rejects what this engine cannot deliver. */
function messageTextOf(input: SendInput): string {
  if ((input.context ?? []).length > 0) throw unsupported("contextInjection");
  if (input.message.some((part) => part.type === "image")) throw unsupported("images");
  return input.message.map((part) => (part.type === "text" ? part.text : "")).join("\n");
}
