/**
 * A wave's orchestrator session as a look reads it (`readWaveOrchestrator`): its turns with their calls, answers and
 * usage, the running turn's subject and the coders' questions its turns answered.
 * - A question's answer is what its turn sent the asking task with `tasks.message` (by key or id), never the turn's
 *   last message: that reaches no coder
 * - The running turn is the latest `orchestrator_launch`'s while `ORCHESTRATOR_TURN_LOCK` is held, also before its
 *   prompt reaches the session file
 * - Its turns and summary come from one parse, cached by `cachedSummary` (`task-views.ts`); a changed `SessionTurn`
 *   raises `SNAPSHOT_VERSION`
 * - Read by the wave's look (`wave-views.ts`), the orchestrator views of `waves.list` and the plan report
 */
import type { AgentLaunch, OrchestratorView, Usage, WaveDeclaration } from "../answers.ts";
import { join } from "node:path";
import { ORCHESTRATOR_TURN_LOCK, orchestratorHome } from "./orchestrator.ts";
import { cachedSummary, summarize, type SessionSummary } from "../task/task-views.ts";
import { messageText } from "../task/state.ts";
import { addUsage, isRecord } from "../base/util.ts";
import { lockHeld } from "../base/lock.ts";
import { agentSessions, type AgentRecord } from "../agents/agent-runs.ts";
import { callUsage } from "../agents/metrics.ts";
import { orchestratorTurnAt, type OrchestratorTurn, type WaveEvent } from "./wave-record.ts";

type OrchestratorCall = SessionTurn["calls"][number];

/** An orchestrator's `factory` call adding tasks to its wave (`waves.add`). */
export const isWavesAddCall = (call: OrchestratorCall): boolean => call.name === "factory" && call.arguments.action === "waves.add" && Array.isArray(call.arguments.tasks);

/**
 * One turn of the orchestrator's session: its tool calls (`isRefused`: its tool result is an error), its last answer, its
 * usage, when it began and last wrote.
 */
type SessionTurn = { calls: { name: string; arguments: Record<string, unknown>; isRefused?: boolean }[]; answer: string; usage: Usage | null; began: string; last: string };

function orchestratorTurns(entries: Record<string, unknown>[]): SessionTurn[] {
  const turns: SessionTurn[] = [];
  const callsById = new Map<string, OrchestratorCall>();
  for (const entry of entries) {
    const message = entry.type === "message" && isRecord(entry.message) ? entry.message : null;
    const at = String(entry.timestamp);
    if (message?.role === "user") turns.push({ calls: [], answer: "", usage: null, began: at, last: at });
    const turn = turns.at(-1);
    if (turn === undefined) continue;
    turn.usage = addUsage(turn.usage, callUsage(entry));
    const refusedCall = message?.role === "toolResult" && message.isError === true ? callsById.get(String(message.toolCallId)) : undefined;
    if (refusedCall !== undefined) refusedCall.isRefused = true;
    if (message?.role !== "assistant") continue;
    turn.last = at;
    const text = messageText(message).trim();
    if (text !== "") turn.answer = text;
    const parts = Array.isArray(message.content) ? message.content : [];
    for (const part of parts) {
      if (!isRecord(part) || part.type !== "toolCall") continue;
      const call: OrchestratorCall = { name: String(part.name), arguments: isRecord(part.arguments) ? part.arguments : {} };
      turn.calls.push(call);
      if (typeof part.id === "string") callsById.set(part.id, call);
    }
  }
  return turns;
}

/**
 * A coder's question the orchestrator was asked, with its answer: the text of the `tasks.message` calls the session turn
 * its launch started sent to the asking task, empty when it sent none (passed on, or no answer).
 */
type OrchestratorQuestion = OrchestratorView["questions"][number];

/**
 * The texts `turn` delivered with `tasks.message` to the task `key` (id `taskId`), joined; a refused call delivered nothing.
 * The call names the task by `key`, or by `id` holding its key, its id or a prefix of the id.
 */
function answerSentTo(turn: SessionTurn, key: string, taskId: string | null): string {
  const namesTask = (args: Record<string, unknown>): boolean => {
    if (args.key === key || args.id === key) return true;
    return taskId !== null && typeof args.id === "string" && args.id !== "" && taskId.startsWith(args.id);
  };
  const isDelivered = (call: OrchestratorCall): boolean => call.name === "factory" && call.arguments.action === "tasks.message" && call.isRefused !== true;
  const texts = turn.calls
    .filter((call) => isDelivered(call) && namesTask(call.arguments))
    .map((call) => String(call.arguments.text ?? "").trim());
  return texts.filter((text) => text !== "").join("\n\n");
}

/**
 * A wave's orchestrator session as read once per look: its turns, its summary, its running turn's subject, the questions its
 * turns answered, its last recorded launch. Subjects come from the turns recorded by the wave's launches.
 */
export type WaveOrchestrator = { turns: SessionTurn[]; summary: SessionSummary; subject: OrchestratorTurn | null; questions: OrchestratorQuestion[]; agent: AgentLaunch | null };

/** The orchestrator of `wave`, null before its first turn; `events`: the wave's log, `waveRecords`: its agent records. */
export async function readWaveOrchestrator(wave: WaveDeclaration, events: WaveEvent[], waveRecords: readonly AgentRecord[]): Promise<WaveOrchestrator | null> {
  const session = agentSessions(waveRecords, `orchestrator:${wave.id}`).at(-1);
  if (session === undefined) return null;
  const { turns, ...summary } = await cachedSummary(session, ".orchestrator.json", (entries) => ({ ...summarize(entries), turns: orchestratorTurns(entries) }));
  const hasEntries = summary.started !== null;
  if (!hasEntries) return null;
  const { dir } = orchestratorHome(wave.id);
  const launch = events.findLast((event) => event.kind === "orchestrator_launch");
  const isTurnRunning = await lockHeld(join(dir, ORCHESTRATOR_TURN_LOCK));
  // The running turn is the latest launch's, also before its prompt reaches the session file.
  const subject = isTurnRunning ? (launch?.turn ?? null) : null;
  const questions = turns.flatMap((turn) => {
    const asked = orchestratorTurnAt(events, turn.began);
    if (asked === null || typeof asked !== "object") return [];
    const started = events.findLast((event) => event.kind === "task" && event.key === asked.task);
    const answer = answerSentTo(turn, asked.task, started?.kind === "task" ? started.taskId : null);
    return [{ task: asked.task, question: asked.question, answer }];
  });
  return { turns, summary, subject, questions, agent: launch?.agent ?? null };
}

export function turnsTime(turns: SessionTurn[]): number {
  return turns.reduce((total, turn) => total + Date.parse(turn.last) - Date.parse(turn.began), 0);
}
