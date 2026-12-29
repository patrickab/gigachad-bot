/**
 * A wave's orchestrator session as a look reads it (`readWaveOrchestrator`): its turns with their calls, answers and
 * usage, the running turn's subject and the questions the wave's coders asked it, with its answers.
 * - A coder's question is a pool message its turn's prompt quotes, found by the text an agent reads of a message
 *   (`agentText.ts` of harness-bridge); one it was not given yet comes from the view of the task that waits on it. The
 *   pools are never asked: they need the tool server and forget old messages
 * - Its answer is the `reply` that names it, or what `tasks.message` (by key or id) sent its task while it was open,
 *   never the turn's last message: that reaches no coder
 * - A wave of an earlier release had a turn per question (`turn: {task, question}` of its launch), answered with
 *   `tasks.message` only
 * - The running turn is the latest `orchestrator_launch`'s while `ORCHESTRATOR_TURN_LOCK` is held, also before its
 *   prompt reaches the session file
 * - Its turns and summary come from one parse, cached by `cachedSummary` (`task-views.ts`); a changed `SessionTurn`
 *   raises `SNAPSHOT_VERSION`
 * - Read by the wave's look (`wave-views.ts`), the orchestrator views of `waves.list` and the plan report
 * - The home of where that session lies (`orchestratorHome`) and of what one wake-up did and cost (`turnsSince`,
 *   `usageOutsideSince`, `isActingCall`), which `orchestrator.ts` records as a run fact; `role-figures.ts` splits the
 *   relay turns by `isActingCall` too
 */
import { RULE_ON_FINDINGS } from "agent-definitions/contracts";
import type { AgentLaunch, OrchestratorView, TaskView, Usage, WaveDeclaration } from "../answers.ts";
import { join } from "node:path";
import { cachedSummary, summarize, type SessionSummary } from "../task/task-views.ts";
import { messageText } from "../task/state.ts";
import { addUsage, isRecord } from "../base/util.ts";
import { lockHeld } from "../base/lock.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { agentSessions, type AgentRecord } from "../agents/agent-runs.ts";
import { parsePool } from "../agents/messages.ts";
import { callUsage } from "../agents/metrics.ts";
import { isMessageTool } from "../agents/session-figures.ts";
import { agentSessionEntries } from "../agents/thread-transcript.ts";
import { orchestratorTurnAt, type OrchestratorTurn, type WaveEvent } from "./wave-record.ts";
import { waveDir } from "./wave-store.ts";

/** In the orchestrator's directory: held while a turn runs, so views know one does. */
export const ORCHESTRATOR_TURN_LOCK = "turn.lock";
/** The session directory (brief, turn lock) and the session id of the orchestrator of wave `waveId`, beside the wave's reviews; the id holds the wave, so `findSession` finds this wave's session. */
export function orchestratorHome(waveId: string): { dir: string; sessionId: string } {
  return { dir: join(waveDir(waveId), "orchestrator"), sessionId: `orchestrator-${waveId}` };
}

type OrchestratorCall = SessionTurn["calls"][number];

/** An orchestrator's `factory` call adding tasks to its wave (`waves.add`). */
export const isWavesAddCall = (call: OrchestratorCall): boolean => call.name === "factory" && call.arguments.action === "waves.add" && Array.isArray(call.arguments.tasks);

/** The `factory` actions of an orchestrator with `mutates: true`. Named here because the actions lie above wave/; a test compares them. */
const CHANGING_ACTIONS: readonly unknown[] = ["waves.add", "tasks.update", "tasks.retry", "tasks.cancel", "tasks.message", "graph.apply"];
/** The actions of the message tool that tell somebody something. */
const TELLING_ACTIONS: readonly unknown[] = ["send", "ask", "reply"];

/** Whether `call` changed or told something; a refused one did not. */
export function isActingCall({ name, arguments: { action }, isRefused }: OrchestratorCall): boolean {
  if (isRefused === true) return false;
  if (name === "factory") return CHANGING_ACTIONS.includes(action);
  if (isMessageTool(name)) return TELLING_ACTIONS.includes(action);
  return name === "contract_write" || name === RULE_ON_FINDINGS.name;
}

/** A pool question as a prompt quotes it. `isPausing`: asked without a default, its coder waits for the answer. */
type QuotedQuestion = { id: string; pool: string; text: string; isPausing: boolean };

/**
 * One turn of the orchestrator's session: its tool calls (`isRefused`: its tool result is an error; `repliedTo`: the id
 * of the pool question it answered), the pool questions its prompt gave it, its last answer, its usage, when it began
 * and last wrote.
 */
type SessionTurn = {
  calls: { name: string; arguments: Record<string, unknown>; isRefused?: boolean; repliedTo?: string }[];
  givenQuestions: QuotedQuestion[];
  answer: string;
  usage: Usage | null;
  began: string;
  last: string;
};

/** A question as its recipient reads it: heading with id and pool, text, data, what the asker does meanwhile, how to reply. */
const QUOTED_QUESTION =
  /^Question (?<id>\S+) from .* in pool "(?<pool>[^"\n]+)":\n\n(?<text>[\s\S]*?)\n\n(?:Data:\n[\s\S]*?\n\n)?(?:(?<pausing>The asker gave no default)|Until you answer, the asker goes on with: )[\s\S]*?messageId: "\k<id>"/gm;
/** The result of a `reply`, which may have named its question by the asker alone. */
const REPLY_RESULT = /^Answer to question (\S+) stored/;

function quotedQuestions(prompt: string): QuotedQuestion[] {
  return [...prompt.matchAll(QUOTED_QUESTION)].map(({ groups }) => {
    const { id, pool, text, pausing } = groups!;
    return { id, pool, text, isPausing: pausing !== undefined };
  });
}

/** Marks `call` with what its tool result says. */
function applyResult(call: OrchestratorCall, result: Record<string, unknown>): void {
  if (result.isError === true) call.isRefused = true;
  else if (isMessageTool(call.name)) call.repliedTo = REPLY_RESULT.exec(messageText(result))?.[1];
}

function orchestratorTurns(entries: Record<string, unknown>[]): SessionTurn[] {
  const turns: SessionTurn[] = [];
  const callsById = new Map<string, OrchestratorCall>();
  for (const entry of entries) {
    const message = entry.type === "message" && isRecord(entry.message) ? entry.message : null;
    const at = String(entry.timestamp);
    if (message?.role === "user") turns.push({ calls: [], givenQuestions: quotedQuestions(messageText(message)), answer: "", usage: null, began: at, last: at });
    const turn = turns.at(-1);
    if (turn === undefined) continue;
    turn.usage = addUsage(turn.usage, callUsage(entry));
    const endedCall = message?.role === "toolResult" ? callsById.get(String(message.toolCallId)) : undefined;
    if (endedCall !== undefined) applyResult(endedCall, message!);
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
 * The turns of `session` that began at `since` (ISO) or later; none when its thread cannot be read. One wake-up holds
 * several when a refused closing, a notice or a rate limit gave it another prompt.
 */
export async function turnsSince(session: AgentSession, since: string): Promise<SessionTurn[]> {
  const turns = orchestratorTurns(await agentSessionEntries(session));
  return turns.filter((turn) => Date.parse(turn.began) >= Date.parse(since));
}

/** The usage of what the thread of `session` was asked outside its conversation from `since` (ISO) on, null when none is known. */
export async function usageOutsideSince(session: AgentSession, since: string): Promise<Usage | null> {
  const entries = await agentSessionEntries(session);
  const asked = entries.filter((entry) => entry.type === "usage" && Date.parse(String(entry.timestamp)) >= Date.parse(since));
  return asked.reduce<Usage | null>((sum, entry) => addUsage(sum, callUsage(entry)), null);
}

/** A coder's question to the orchestrator with the orchestrator's answer, empty while it gave none (passed on, or not answered). */
type OrchestratorQuestion = OrchestratorView["questions"][number];

/**
 * The text `call` delivered with `tasks.message` to the task `key` (id `taskId`), "" for any other or a refused call.
 * The call names the task by `key`, or by `id` holding its key, its id or a prefix of the id.
 */
function textSentTo(call: OrchestratorCall, key: string, taskId: string | null): string {
  const { action, key: namedKey, id, text } = call.arguments;
  const isDelivered = call.name === "factory" && action === "tasks.message" && call.isRefused !== true;
  const isIdOfTask = taskId !== null && typeof id === "string" && id !== "" && taskId.startsWith(id);
  const namesTask = namedKey === key || id === key || isIdOfTask;
  return isDelivered && namesTask ? String(text ?? "").trim() : "";
}

function startedTaskId(events: readonly WaveEvent[], key: string): string | null {
  const started = events.findLast((event) => event.kind === "task" && event.key === key);
  return started?.kind === "task" ? started.taskId : null;
}

/** The questions with a turn of their own, of a wave of an earlier release. */
function questionsOfTurns(turns: readonly SessionTurn[], events: WaveEvent[]): OrchestratorQuestion[] {
  return turns.flatMap((turn) => {
    const asked = orchestratorTurnAt(events, turn.began);
    if (asked === null || typeof asked !== "object") return [];
    const taskId = startedTaskId(events, asked.task);
    const texts = turn.calls.map((call) => textSentTo(call, asked.task, taskId));
    return [{ task: asked.task, question: asked.question, answer: texts.filter((text) => text !== "").join("\n\n") }];
  });
}

/**
 * The pool questions of the wave's coders its turns were given, once each: a turn cut short is given them again.
 * A `tasks.message` answers the question its task waits on, else the newest open one.
 */
function questionsOfPools(wave: string, turns: readonly SessionTurn[], events: readonly WaveEvent[]): OrchestratorQuestion[] {
  const replyCalls = turns.flatMap((turn) => turn.calls).filter((call) => call.repliedTo !== undefined);
  const replies = new Map(replyCalls.map((call) => [call.repliedTo, String(call.arguments.message).trim()]));
  const questions = new Map<string, OrchestratorQuestion & { isPausing: boolean }>();
  for (const { givenQuestions, calls } of turns) {
    for (const { id, pool, text, isPausing } of givenQuestions) {
      const ref = parsePool(pool);
      const isOfCoder = ref?.kind === "coder" && "key" in ref && ref.wave === wave;
      if (isOfCoder && !questions.has(id)) questions.set(id, { task: ref.key, question: text, answer: replies.get(id) ?? "", isPausing });
    }
    for (const call of calls) {
      const open = [...questions.values()].filter(({ task, answer }) => answer === "" && textSentTo(call, task, startedTaskId(events, task)) !== "");
      const answered = open.find(({ isPausing }) => isPausing) ?? open.at(-1);
      if (answered !== undefined) answered.answer = String(call.arguments.text).trim();
    }
  }
  return [...questions.values()].map(({ task, question, answer }) => ({ task, question, answer }));
}

/** The questions the tasks `views` wait on that `listed` lacks: no turn was given them yet. */
function questionsNotGiven(views: ReadonlyMap<string, Pick<TaskView, "question">>, listed: readonly OrchestratorQuestion[]): OrchestratorQuestion[] {
  return [...views].flatMap(([key, { question }]) => {
    const isListed = listed.some((other) => other.task === key && other.question.trim() === question?.trim());
    return question === null || isListed ? [] : [{ task: key, question, answer: "" }];
  });
}

/**
 * A wave's orchestrator session as read once per look: its turns, its summary, its running turn's subject, the questions of
 * the wave's coders, its last recorded launch. Subjects come from the turns recorded by the wave's launches.
 */
export type WaveOrchestrator = { turns: Omit<SessionTurn, "givenQuestions">[]; summary: SessionSummary; subject: OrchestratorTurn | null; questions: OrchestratorQuestion[]; agent: AgentLaunch | null };

/** The orchestrator of `wave`, null before its first turn; `events`: the wave's log, `waveRecords`: its agent records, `views`: its started tasks by key. */
export async function readWaveOrchestrator(wave: WaveDeclaration, events: WaveEvent[], waveRecords: readonly AgentRecord[], views: ReadonlyMap<string, TaskView>): Promise<WaveOrchestrator | null> {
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
  const givenQuestions = [...questionsOfTurns(turns, events), ...questionsOfPools(wave.id, turns, events)];
  const questions = [...givenQuestions, ...questionsNotGiven(views, givenQuestions)];
  return { turns, summary, subject, questions, agent: launch?.agent ?? null };
}

export function turnsTime(turns: readonly Pick<SessionTurn, "began" | "last">[]): number {
  return turns.reduce((total, turn) => total + Date.parse(turn.last) - Date.parse(turn.began), 0);
}
