/**
 * Output limits of a task's agent (coder, documenter), counted over its session's entries, without Pi or I/O: for a Pi
 * coder (`pi/task-session.ts`) and a thread coder (`thread-task.ts`) alike.
 * - Tokens are the `usage.output` of assistant messages (thinking included); a span counts those after the last entry
 *   that opens it, so a runner restart inside a round loses nothing
 * - Round span: opened by a `factory-round` entry. Report span: also by a file change or a report, which is an `ask` of
 *   `intercom` or the retired `factory_ask_supervisor`; the call's own message is not counted
 * - Trap: a `intercom` call without its arguments counts as no report, so `stepEntry` needs them of it
 * - Each telling is a `custom_message` entry of its own type: told once per span, a new span may be told again
 * - The stop told in the current round means: no more tool calls but `coder_done`, the round ends blocked with
 *   `OUTPUT_LIMIT_REASON` (the host acts on it). An agent without that tool (a thread of an older release) is asked for text
 * - The orchestrator's notice (`dueOrchestratorNotice`, for `wave/orchestrator.ts`): told once
 *   per crossing of `ORCHESTRATOR_NOTICE_TOKENS` since its last prompt or call that returns a result; no stop
 * - `boundaryDrafts` is what an agent is told at a step boundary: a sync of its worktree, then its limit
 */
import { CODER_DONE } from "agent-definitions/contracts";
import type { Settings } from "../answers.ts";
import { isRecord } from "../base/util.ts";
import { FILE_CHANGE_TOOLS, isMessageAsk, MESSAGE_TOOL_NAME, PI_MESSAGE_TOOL_NAME } from "../agents/session-figures.ts";

/** The reason a task rests `blocked` with after its stop. */
export const OUTPUT_LIMIT_REASON = "output limit";
const STOP_REQUEST = `call ${CODER_DONE.name} now, with what is unfinished`;
const STOP_REQUEST_WITHOUT_TOOL = "write your handoff as text, no tool call";
/** Why a tool call after the stop is refused. */
export const outputStopRefusal = (hasHandOverTool: boolean): string =>
  `the round reached its output limit: ${hasHandOverTool ? STOP_REQUEST : STOP_REQUEST_WITHOUT_TOOL}`;
export const OUTPUT_REPORT_TYPE = "factory-output-report";
export const OUTPUT_STOP_TYPE = "factory-output-stop";

const RETIRED_REPORT_TOOL = "factory_ask_supervisor";

export const ORCHESTRATOR_NOTICE_TOKENS = 40_000;
export const ORCHESTRATOR_NOTICE_TYPE = "factory-orchestrator-notice";
// By name alone: a thread's step tells no arguments, so any message call counts, not only its `ask`.
const ORCHESTRATOR_RESULT_TOOLS = ["factory", "contract_write", MESSAGE_TOOL_NAME, PI_MESSAGE_TOOL_NAME, "ask_supervisor", "orchestration_done", "rule_on_findings"];

export type SessionEntry = { type: string; customType?: unknown; message?: unknown };
export type OutputSpan = { tokens: number; isTold: boolean };
export type OutputTelling = "report" | "stop";

function assistantMessage(entry: SessionEntry): Record<string, unknown> | undefined {
  const { message } = entry;
  return entry.type === "message" && isRecord(message) && message.role === "assistant" ? message : undefined;
}

function outputTokens(entry: SessionEntry): number {
  const usage = assistantMessage(entry)?.usage;
  return isRecord(usage) && typeof usage.output === "number" ? usage.output : 0;
}

function toolCalls(entry: SessionEntry): Record<string, unknown>[] {
  const content = assistantMessage(entry)?.content;
  return Array.isArray(content) ? content.filter((part) => isRecord(part) && part.type === "toolCall") : [];
}

/** Whether the entry is an assistant message calling one of `tools`. */
export const callsTool = (entry: SessionEntry, tools: readonly string[]): boolean => toolCalls(entry).some((call) => tools.includes(call.name as string));

const isEntryOf = (entry: SessionEntry, type: string): boolean => (entry.type === "custom" || entry.type === "custom_message") && entry.customType === type;

/** The output tokens after the last entry `opensSpan` holds for, and whether a `toldType` message came after it. */
export function outputSpan(entries: Iterable<SessionEntry>, opensSpan: (entry: SessionEntry) => boolean, toldType: string): OutputSpan {
  let span: OutputSpan = { tokens: 0, isTold: false };
  for (const entry of entries) {
    if (opensSpan(entry)) span = { tokens: 0, isTold: false };
    else if (isEntryOf(entry, toldType)) span = { ...span, isTold: true };
    else span = { ...span, tokens: span.tokens + outputTokens(entry) };
  }
  return span;
}

/** A tool call of a step: its bare name, with its arguments where the caller knows them. */
export type StepCall = string | { name: string; arguments: unknown };

/** An assistant message of one step of a thread's run, as the spans count it. */
export function stepEntry(calls: readonly StepCall[], outputTokenCount: number): SessionEntry {
  const content = calls.map((call) => ({ type: "toolCall", ...(typeof call === "string" ? { name: call } : call) }));
  return { type: "message", message: { role: "assistant", content, usage: { output: outputTokenCount } } };
}

/** An orchestrator's span of output opens with a prompt or a call that returns a result. */
const opensOrchestratorSpan = (entry: SessionEntry): boolean =>
  callsTool(entry, ORCHESTRATOR_RESULT_TOOLS) || (entry.type === "message" && isRecord(entry.message) && entry.message.role === "user");

/** The notice an orchestrator is told before its next model request, null when none is due. */
export function dueOrchestratorNotice(entries: Iterable<SessionEntry>): string | null {
  const span = outputSpan(entries, opensOrchestratorSpan, ORCHESTRATOR_NOTICE_TYPE);
  if (span.isTold || span.tokens < ORCHESTRATOR_NOTICE_TOKENS) return null;
  return `You have written ${ORCHESTRATOR_NOTICE_TOKENS} output tokens since your last result. Submit what you have through the tool this turn asks for, or ask the supervisor.`;
}

const opensRound = (entry: SessionEntry): boolean => isEntryOf(entry, "factory-round");
const opensReport = (entry: SessionEntry): boolean =>
  opensRound(entry) || callsTool(entry, [...FILE_CHANGE_TOOLS, RETIRED_REPORT_TOOL]) || toolCalls(entry).some(isMessageAsk);

/** Whether the stop was told in the current round: the agent's tool calls are refused and its round ends blocked. */
export function isOutputStopped(entries: Iterable<SessionEntry>): boolean {
  return outputSpan(entries, opensRound, OUTPUT_STOP_TYPE).isTold;
}

/** The telling due now under the task's settings, null when none; a limit absent or 0 never fires. */
export function dueTelling(entries: readonly SessionEntry[], settings: Settings): OutputTelling | null {
  const { outputReportTokens = 0, outputStopTokens = 0 } = settings;
  const round = outputSpan(entries, opensRound, OUTPUT_STOP_TYPE);
  if (round.isTold) return null;
  if (outputStopTokens > 0 && round.tokens >= outputStopTokens) return "stop";
  const report = outputSpan(entries, opensReport, OUTPUT_REPORT_TYPE);
  if (outputReportTokens > 0 && !report.isTold && report.tokens >= outputReportTokens) return "report";
  return null;
}

/** The message that tells the agent, a user-role `custom_message` draft. */
export function tellingDraft(telling: OutputTelling, settings: Settings, hasHandOverTool: boolean) {
  const stopRequest = hasHandOverTool
    ? `Do no further work: ${STOP_REQUEST}. Every other tool call is refused.`
    : "Write your report now as text, with the handoff your instructions describe, the state of each file and the next steps. Do no further work: every tool call is refused.";
  const text =
    telling === "report"
      ? `You have written ${settings.outputReportTokens} output tokens since your last file change or report. Report now: ask your partner through intercom, without a default: where you are, what is unclear, what you would do next.`
      : `This round reached its output limit of ${settings.outputStopTokens} tokens. ${stopRequest}`;
  return { type: "custom_message" as const, customType: telling === "report" ? OUTPUT_REPORT_TYPE : OUTPUT_STOP_TYPE, content: text, display: true };
}

/**
 * The messages due at a step boundary of a running agent. `goesOn`: another model request follows anyway. A report is
 * asked only of an agent that goes on; the stop always gets its one turn to hand over.
 */
export async function boundaryDrafts<SyncDraft>(entries: readonly SessionEntry[], settings: Settings, { goesOn, hasHandOverTool }: { goesOn: boolean; hasHandOverTool: boolean }, sync: () => Promise<SyncDraft | undefined>) {
  const telling = dueTelling(entries, settings);
  // A stopped coder may only hand over: no conflict to resolve is put before it.
  const isStopping = telling === "stop" || isOutputStopped(entries);
  const synced = isStopping ? undefined : await sync();
  const isTold = telling === "stop" || (telling === "report" && (goesOn || synced !== undefined));
  return [...(synced === undefined ? [] : [synced]), ...(isTold ? [tellingDraft(telling, settings, hasHandOverTool)] : [])];
}
