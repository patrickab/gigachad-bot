/**
 * `waves.message`: what the owner or the supervisor says to a wave's orchestrator, stored in the wave's own message pool.
 * - The author is the supervisor when a session calls, else the owner
 * - It answers the open question the call names, else the orchestrator's newest. One without a pool message is known to the wave's log alone: the
 *   text goes as a plain message, and the pool's kind (`plan/message-kinds.ts`) closes the question in the log
 * - Whoever answered the same question a moment earlier makes the call `refused`
 * - The wave is woken by the tool server, where the message arrives, never from here
 */
import type { MessageId } from "harness-bridge/message-pools";
import { say } from "../agents/message-client.ts";
import { poolName, postAddress } from "../agents/messages.ts";
import type { WaveView } from "../answers.ts";
import { FactoryError, nonEmpty, short } from "../base/util.ts";
import { openOrchestratorQuestion } from "./wave-questions.ts";
import { waveFinal } from "./wave-record.ts";
import { findWave, readWave } from "./wave-store.ts";
import { lookWave } from "./wave-views.ts";

/** `origin`: the calling session. `named`: the id of the question it answers. `question`: the text of the question the message answered, null when none was open. */
export async function messageOrchestrator(waveId: string, message: string, origin: string | undefined, named?: string): Promise<{ wave: WaveView; question: string | null; author: "owner" | "supervisor" }> {
  const text = nonEmpty(message);
  if (text === undefined) throw new FactoryError("invalid", "waves.message: text must not be empty");
  const { id } = (await findWave(waveId)).declaration;
  const { fold, events } = await readWave(id);
  if (fold.goal === undefined) throw new FactoryError("refused", `wave ${short(id)} was declared with tasks: it has no orchestrator`);
  if (waveFinal(fold.stage)) throw new FactoryError("refused", `wave ${short(id)} is ${fold.stage}: its orchestrator takes no more turns`);

  const newest = openOrchestratorQuestion(events);
  const pool = poolName({ kind: "orchestrator", wave: id });
  const author = origin === undefined ? "owner" : "supervisor";
  const { answered } = await say({
    pool,
    from: postAddress({ role: "supervisor", pool }),
    to: postAddress({ role: "orchestrator", wave: id }),
    text,
    author,
    question: (named ?? newest?.id) as MessageId | null | undefined,
  });
  return { wave: (await lookWave(id)).view, question: answered?.text ?? newest?.text ?? null, author };
}
