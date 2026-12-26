/**
 * The switch to the message pools for a wave whose live runner is of a release without them (contract pools-build,
 * "Older runners"): what waits in the pools for its orchestrator is handed over as `message` events of the wave's log,
 * the form that runner reads. The tool server calls it for each arrived message and at each look.
 * - A handed-over event names its pool message, so a repeated handover, also after a crash before the confirmation,
 *   writes nothing twice, and a runner of this release that comes next does not give the message a second time
 * - The event closes an open question without an id, as that release closes it. `wave-questions.ts` records no answer
 *   meanwhile; when the older runner ended before the handover, that answer is recorded here
 * - For a wave without such a runner nothing is written in the old form
 *
 * Delete it, with `hasOlderWaveRunner` (`base/release-roots.ts`) and its uses, once no wave runner started from a release
 * without `src/agents/message-client.ts` lives on any machine and no wave has an untold `message` event with an id.
 * Events other code writes without an id (`wave-task-steps.ts`) do not depend on it.
 */
import type { PoolMessage } from "harness-bridge/message-pools";
import { confirmMessages, pendingMessages } from "../agents/message-client.ts";
import type { PendingMessage } from "../agents/message-host.ts";
import { messageData, poolName, postAddress } from "../agents/messages.ts";
import { hasOlderWaveRunner } from "../base/release-roots.ts";
import { openQuestionWithoutId, recordAnswerWait, recordOrchestratorAnswer } from "./wave-questions.ts";
import type { WaveEvent } from "./wave-record.ts";
import { appendWaveEvents, readWave } from "./wave-store.ts";

/** Ids of the pool messages the log holds as `message` events. */
export function handedOverMessageIds(events: readonly WaveEvent[]): Set<string> {
  return new Set(events.flatMap((event) => (event.kind === "message" ? (event.message ?? []) : [])));
}

/** Hands the messages waiting for the wave's orchestrator to a live runner of an older release; answers whether it did: the wave needs a poke then. */
export async function handOverToOlderRunner(wave: string): Promise<boolean> {
  const post = postAddress({ role: "orchestrator", wave });
  const waiting = await pendingMessages(post);
  if (waiting.length === 0) return false;
  if (!(await hasOlderWaveRunner(wave))) {
    await recordMissedAnswer(wave, waiting);
    return false;
  }

  await logMessages(wave, waiting);
  const logged = handedOverMessageIds((await readWave(wave)).events);
  const handedOver = waiting.map(({ message }) => message.id).filter((id) => logged.has(id));
  if (handedOver.length > 0) await confirmMessages(post, handedOver);
  return handedOver.length > 0;
}

/** Appends those of `waiting` the log does not hold yet. */
async function logMessages(wave: string, waiting: readonly PendingMessage[]): Promise<void> {
  let askedAt: string | undefined;
  const appended = await appendWaveEvents(wave, async () => {
    const { events } = await readWave(wave);
    const logged = handedOverMessageIds(events);
    const unlogged = waiting.filter(({ message }) => !logged.has(message.id));
    // A runner that ended meanwhile is followed by one that fetches the messages itself.
    if (unlogged.length === 0 || !(await hasOlderWaveRunner(wave))) return null;
    askedAt = openQuestionWithoutId(events)?.at;
    return unlogged.map((pending) => ({ kind: "message", text: textForOlderRunner(wave, pending), message: pending.message.id }));
  });
  if (appended !== null && askedAt !== undefined) await recordAnswerWait(wave, askedAt);
}

/** That release titles every message as its supervisor's: only one of somebody else, or of another kind, needs its whole text with sender and kind. */
function textForOlderRunner(wave: string, { message, text }: PendingMessage): string {
  const supervisor = postAddress({ role: "supervisor", pool: poolName({ kind: "orchestrator", wave }) });
  const isPlainWordOfSupervisor = message.kind === "message" && message.from === supervisor;
  return isPlainWordOfSupervisor ? message.text : text;
}

/** Records the answer to an open question without an id that was not recorded as the message was stored: an older runner lived then. */
async function recordMissedAnswer(wave: string, waiting: readonly PendingMessage[]): Promise<void> {
  const question = openQuestionWithoutId((await readWave(wave)).events);
  if (question === undefined) return;
  const ownPool = poolName({ kind: "orchestrator", wave });
  const isAnswer = (message: PoolMessage) => message.pool === ownPool && message.kind === "message" && messageData(message).author !== undefined && message.at >= question.at;
  if (waiting.some(({ message }) => isAnswer(message))) await recordOrchestratorAnswer(wave, null);
}
