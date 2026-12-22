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
// - An output schema goes out on the `message.dispatch` as `outputSchema`; the fork asks the harness for the JSON as
//   the final message and records the value on the run (read by `mapping.ts`)
// - Context blocks go out as `message.dispatch`'s `context` records, referenced from the text (see `mapping.ts`);
//   the fork expands them at turn start and at a steer, for every driver alike
// - Every message `send` dispatches carries its text as `titleSeed`: the fork uses it only for a thread without
//   messages whose title is still its placeholder, titles the thread with it and has the title generated (see
//   `DEFAULT_SESSION_TITLE`); a message without one never titles the thread
// - Starting a turn on an idle session and steering into the run in progress are shared with `injectedContext.ts`
//   (`startIdleTurn`, `runInProgressOf`, `steerRun`, `dispatchMessage`)
// - Declares the capabilities it supports in `CAPABILITIES`, and per bare harness those its conformance run has not
//   proven in `UNPROVEN_CAPABILITIES_BY_HARNESS`; `engine.ts` assembles the engine's and each harness's set from them
// - `send` rejects `unsupported` for each capability the input uses that the session's harness does not declare,
//   as `engine.ts` answers them per harness (`HarnessCapabilities`)
// Works with `engine.ts` (delegates here), `threadRuns.ts` (following runs), `mapping.ts` (run states, turn ids,
// context references), `injectedContext.ts` (delivers through the same machinery).
import {
  EngineError,
  type Capability,
  type Engine,
  type HarnessId,
  type SessionId,
  type TurnId,
} from "harness-bridge";

import { translatingWireErrors, unsupported } from "./errors";
import { encodeTurnId, isRunActive, isRunHeld, withContextReferences } from "./mapping";
import { watchThreadRuns } from "./threadRuns";
import type { Wire } from "./wire";
import { SUMMARY_FIELDS, type T3MessageContext, type T3Run, type T3Thread, type T3ThreadProjection } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set([
  "steer",
  "queue",
  "structuredOutput",
  "contextInjection",
  "images",
]);

/** Per bare harness id, capabilities of a group's `CAPABILITIES` that harness does not declare. */
export type UnprovenCapabilitiesByHarness = Readonly<Record<string, readonly Capability[]>>;

export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {
  "claude-bare": ["contextInjection"],
  "codex-bare": ["contextInjection"],
};

/** The capabilities a session of `harness` supports. */
export type HarnessCapabilities = (harness: HarnessId) => ReadonlySet<Capability>;

// `server` does not release the fork's held queues the way a UI source (`web`) does.
const COMMAND_ORIGIN = { createdBy: "user", creationSource: "server" } as const;

type SendInput = Parameters<Engine["send"]>[1];
type DispatchMode =
  | { type: "start_immediately" }
  | { type: "queue_after_active" }
  | { type: "steer_active"; targetRunId: string };

/** Dispatches one message with `dispatchMode` under `messageId`. */
export type Dispatch = (dispatchMode: DispatchMode, messageId: string) => Promise<unknown>;

export async function send(
  wire: Wire,
  id: SessionId,
  input: SendInput,
  capabilitiesOf: HarnessCapabilities,
): Promise<TurnId> {
  const { thread, runs } = await projectionOf(wire, id);
  const harnessCapabilities = capabilitiesOf(thread.providerInstanceId as HarnessId);
  const missingCapability = capabilitiesUsedBy(input).find((capability) => !harnessCapabilities.has(capability));
  if (missingCapability !== undefined) throw unsupported(missingCapability);

  const schemaFields = input.outputSchema === undefined ? {} : { outputSchema: input.outputSchema };
  const message = messageOf(input);
  const titleSeed = titleSeedOf(message.text);
  const activeRun = runs.find(isRunActive);
  const dispatch: Dispatch = async (dispatchMode, messageId) => {
    const attachments = await persistedImages(wire, id, messageId, input);
    const fields = { ...schemaFields, ...message, titleSeed, attachments, threadId: id, messageId, dispatchMode };
    return dispatchMessage(wire, fields);
  };

  if (activeRun === undefined) return startIdleTurn(wire, id, runs, dispatch);
  switch (input.delivery ?? "send") {
    case "send":
      throw new EngineError("conflict", `Session ${id} is running turn ${activeRun.id}; steer or queue instead`);
    case "queue":
      return startTurn(wire, id, (messageId) => dispatch({ type: "queue_after_active" }, messageId));
    case "steer": {
      const target = runInProgressOf(id, runs);
      const turn = await steerRun(wire, id, target, dispatch);
      if (turn === undefined) {
        throw new EngineError("conflict", `Turn ${target.id} of session ${id} ended before the steer reached it`);
      }
      return turn;
    }
  }
}

/** Starts a turn on a session without an active run, first cancelling its held runs. */
export async function startIdleTurn(
  wire: Wire,
  id: SessionId,
  runs: T3Run[],
  dispatch: Dispatch,
): Promise<TurnId> {
  await cancelRuns(wire, id, runs.filter(isRunHeld));
  return startTurn(wire, id, (messageId) => dispatch({ type: "start_immediately" }, messageId));
}

/** The run a steer joins; rejects `conflict` when the session has only queued runs. */
export function runInProgressOf(id: SessionId, runs: T3Run[]): T3Run {
  const target = runs.find(isRunInProgress);
  if (target === undefined) {
    throw new EngineError("conflict", `Session ${id} has only queued turns, none in progress to steer`);
  }
  return target;
}

/** Steers a message into the run in progress `target`; `undefined` when the run ended before the steer reached it. */
export async function steerRun(
  wire: Wire,
  id: SessionId,
  target: T3Run,
  dispatch: Dispatch,
  messageId: string = crypto.randomUUID(),
): Promise<TurnId | undefined> {
  try {
    await dispatch({ type: "steer_active", targetRunId: target.id }, messageId);
  } catch (error) {
    if (await isRunStillActive(wire, id, target.id)) throw error;
    return undefined;
  }
  return encodeTurnId({ threadId: id, runId: target.id });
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

/** Drops each of `queuedRuns` from the fork's queue: they end `cancelled`. */
export async function cancelRuns(wire: Wire, threadId: SessionId, queuedRuns: T3Run[]): Promise<void> {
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

/** Dispatches a message; without a non-empty `titleSeed` it never titles the thread. */
export function dispatchMessage(
  wire: Wire,
  { titleSeed, ...message }: {
    threadId: string;
    messageId: string;
    text: string;
    context?: T3MessageContext;
    attachments: readonly unknown[];
    dispatchMode: DispatchMode;
    titleSeed?: string;
  },
): Promise<unknown> {
  const isQueued = message.dispatchMode.type === "queue_after_active";
  const hasTitleSeed = titleSeed !== undefined && titleSeed !== "";
  return translatingWireErrors(
    wire.call("orchestration.dispatchCommand", {
      ...COMMAND_ORIGIN,
      ...message,
      ...(hasTitleSeed ? { titleSeed } : {}),
      type: "message.dispatch",
      commandId: crypto.randomUUID(),
      ...(isQueued ? { explicitQueue: true } : {}),
    }),
  );
}

const TITLE_SEED_CHARS = 80;
/** A context reference `[label](t3-context://…)` (see `mapping.ts`); the seed keeps its label. */
const CONTEXT_REFERENCE = /\[([^\]]*)\]\(t3-context:\/\/[^)]*\)/gu;

/** The message text as a provisional title: references as their labels, on one line, cut to `TITLE_SEED_CHARS`. */
export function titleSeedOf(text: string): string {
  const line = text.replace(CONTEXT_REFERENCE, "$1").replace(/\s+/gu, " ").trim();
  return line.length <= TITLE_SEED_CHARS ? line : `${line.slice(0, TITLE_SEED_CHARS - 1).trimEnd()}…`;
}

/** Rejects `not_found` for an unknown session and `unsupported` when its harness does not declare `capability`. */
export async function requireSessionCapability(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  capability: Capability,
): Promise<T3Thread> {
  const { thread } = await projectionOf(wire, id);
  if (!capabilitiesOf(thread.providerInstanceId as HarnessId).has(capability)) throw unsupported(capability);
  return thread;
}

async function runsOf(wire: Wire, threadId: SessionId): Promise<T3Run[]> {
  return (await projectionOf(wire, threadId)).runs;
}

export function projectionOf(wire: Wire, threadId: SessionId): Promise<T3ThreadProjection> {
  return translatingWireErrors(
    wire.call<T3ThreadProjection>("orchestration.getThreadProjection", { threadId, fields: SUMMARY_FIELDS }),
  );
}

async function isRunStillActive(wire: Wire, threadId: SessionId, runId: string): Promise<boolean> {
  const runs = await runsOf(wire, threadId);
  return runs.some((run) => run.id === runId && isRunActive(run));
}

/** An active run that has left the queue: the one a steer joins and an interrupt stops. */
function isRunInProgress(run: T3Run): boolean {
  return isRunActive(run) && run.status !== "queued";
}

/** Every capability the input relies on. */
function capabilitiesUsedBy(input: SendInput): Capability[] {
  const usage: [Capability, boolean][] = [
    ["steer", input.delivery === "steer"],
    ["queue", input.delivery === "queue"],
    ["structuredOutput", input.outputSchema !== undefined],
    ["contextInjection", (input.context ?? []).length > 0],
    ["images", input.message.some((part) => part.type === "image")],
  ];
  return usage.filter(([, isUsed]) => isUsed).map(([capability]) => capability);
}

/**
 * Stores the message's images on the fork for message `messageId` and answers its attachment records for
 * `message.dispatch`; none for a text-only message.
 */
async function persistedImages(
  wire: Wire,
  threadId: SessionId,
  messageId: string,
  input: SendInput,
): Promise<readonly unknown[]> {
  const uploads = input.message.flatMap((part, index) =>
    part.type === "image"
      ? [
          {
            type: "image",
            name: `image-${index + 1}.${part.mimeType.split("/")[1] ?? "png"}`,
            mimeType: part.mimeType,
            sizeBytes: part.data.byteLength,
            dataUrl: `data:${part.mimeType};base64,${Buffer.from(part.data).toString("base64")}`,
          },
        ]
      : [],
  );
  if (uploads.length === 0) return [];
  const result = await translatingWireErrors(
    wire.call<{ attachments: unknown[] }>("assets.persistChatAttachments", { threadId, messageId, attachments: uploads }),
  );
  return result.attachments;
}

/** The message's text and context as the fork takes them; images go out as attachments (`persistedImages`). */
function messageOf(input: SendInput): { text: string; context?: T3MessageContext } {
  const text = input.message.map((part) => (part.type === "text" ? part.text : "")).join("\n");
  const context = input.context ?? [];
  return context.length === 0 ? { text } : withContextReferences(text, context);
}
