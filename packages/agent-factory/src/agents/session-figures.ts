/**
 * An agent's figures from the entries of its Pi session files (contract `agent-table`), without I/O.
 * - Model calls are those of `metrics.ts` (`modelCall`): totals and peak context count `usage` entries (cache_warm) too;
 *   turns count assistant messages only
 * - Waiting is on another party (a scout, the supervisor), never on the model; a task's session leaves out its questions
 * - Trap: Pi stamps a message with its start and the entry with its end; a thread's transcript has the end only, so its
 *   model call starts at the message before it
 * - Estimates (tool argument and result tokens) are characters / `CHARS_PER_TOKEN` of `agent-contexts.ts`, rounded up
 * - The one home of the file-change tools, of the message tool's names and of what an ask is (`task/output-limits.ts`), of the bash exit rule
 *   (`agents/tool-failures.ts`) and of the probe rule (`stats/insights-errors.ts`, `stats/plan-report.ts`): a probe is counted apart, never as a failed call
 * - Imports at run time only `base/util.ts`, `metrics.ts`, `subagents.ts` and `agent-contexts.ts`, so a runner-loaded module may import it
 */
import type { CoderTime, SessionFigures, State, ToolUse } from "../answers.ts";
import { isRecord } from "../base/util.ts";
import { CHARS_PER_TOKEN } from "./agent-contexts.ts";
import { callUsage, modelCall, sumAll } from "./metrics.ts";
import { SPAWN_SUBAGENT_TOOL_NAME } from "./subagents.ts";

type Entry = Record<string, unknown>;

/** The tools whose call changes a file. */
export const FILE_CHANGE_TOOLS: readonly string[] = ["write", "edit", "hashline_edit"];

/** The message pools' tool in the threads of every role. */
export const MESSAGE_TOOL_NAME = "intercom";
/** Its name in a user's own Pi, where another extension may hold `intercom` (`pi-intercom`), and in threads that an older release started. */
export const PI_MESSAGE_TOOL_NAME = "factory_message";
/** Begins the description of the tool under `PI_MESSAGE_TOOL_NAME`. */
export const PI_MESSAGE_TOOL_NOTE = `The factory's \`${MESSAGE_TOOL_NAME}\`, as messages and instructions call it.`;

/** Whether `name`, without a server's prefix, is the message tool under either name. */
export const isMessageTool = (name: unknown): boolean => name === MESSAGE_TOOL_NAME || name === PI_MESSAGE_TOOL_NAME;

const FINAL_STATES: readonly string[] = ["done", "cancelled"] satisfies State[];
const SHELL_COULD_NOT_RUN_EXIT_CODES = [126, 127];
// Pi's bash appends the exit status as a line of its result text.
const COMMAND_EXIT_STATUS = /^Command exited with code (\d+)$/m;

/** Whether a failed result is a bash command that ran and exited non-zero: its result, not a failure; 126/127 (not run) are failures. */
export function isCommandExitResult(toolName: string, text: string): boolean {
  if (toolName !== "bash") return false;
  const exitStatus = COMMAND_EXIT_STATUS.exec(text);
  return exitStatus !== null && !SHELL_COULD_NOT_RUN_EXIT_CODES.includes(Number(exitStatus[1]));
}

// What Pi's bash shows before the exit status when the command printed nothing.
const NO_OUTPUT = "(no output)";
const MISSING_PATH_LINE = /^(?:ls|cat): .*No such file or directory$/m;
const READ_MISSING_FILE = /^ENOENT: no such file or directory/;

/**
 * Whether a failed result only probed: a bash command that exited 1 printing nothing (a grep without a match, `test`),
 * an `ls`/`cat` of a missing path, or a read of a missing file. Its error text must hold the bash exit status line.
 */
export function isProbe(toolName: string, text: string): boolean {
  if (toolName === "read") return READ_MISSING_FILE.test(text);
  if (!isCommandExitResult(toolName, text)) return false;
  const exitStatus = COMMAND_EXIT_STATUS.exec(text)!;
  const output = text.slice(0, exitStatus.index).trim();
  const isSilentNoMatch = exitStatus[1] === "1" && (output === "" || output === NO_OUTPUT);
  return isSilentNoMatch || MISSING_PATH_LINE.test(output);
}

const estimatedTokens = (text: string): number => Math.ceil(text.length / CHARS_PER_TOKEN);
const count = (value: unknown): number => (typeof value === "number" && Number.isFinite(value) ? value : 0);

function messageOf(entry: Entry, role: string): Entry | null {
  const { message } = entry;
  return entry.type === "message" && isRecord(message) && message.role === role ? message : null;
}

function toolCalls(assistant: Entry): Entry[] {
  const { content } = assistant;
  return Array.isArray(content) ? content.filter((part): part is Entry => isRecord(part) && part.type === "toolCall") : [];
}

function resultText(result: Entry): string {
  const { content } = result;
  if (!Array.isArray(content)) return "";
  return content.map((part) => (isRecord(part) && part.type === "text" && typeof part.text === "string" ? part.text : "")).join("\n");
}

function toolUse(tools: Record<string, ToolUse>, name: string): ToolUse {
  tools[name] ??= { calls: 0, outTokens: 0, inTokens: 0 };
  return tools[name];
}

/** The figures of one or several sessions' entries, concatenated. */
export function sessionFigures(entries: readonly Entry[]): SessionFigures {
  const figures = emptyFigures();
  for (const entry of entries) {
    const usage = modelCall(entry)?.usage;
    if (isRecord(usage)) addCallUsage(figures, usage);
    const assistant = messageOf(entry, "assistant");
    if (assistant !== null) addAssistantMessage(figures, assistant);
    const result = messageOf(entry, "toolResult");
    if (result !== null) addToolResult(figures, result);
  }
  const { output } = figures;
  output.text = Math.max(0, output.total - output.reasoning - output.toolArguments);
  figures.waitingMs = waitingOnOthersMs(entries);
  return figures;
}

/** Whether a call is an `ask` of the message tool; false when its arguments are not known. */
export function isMessageAsk(call: Entry): boolean {
  return isMessageTool(call.name) && isRecord(call.arguments) && call.arguments.action === "ask";
}

/** Whether a call starts a subagent; `scout`: in the sessions that have it. */
const startsSubagent = (call: Entry): boolean => call.name === SPAWN_SUBAGENT_TOOL_NAME || call.name === "scout";

/** Whether a call asks a question answered in a later turn; `ask_supervisor`: in the sessions that have it. */
const asksQuestion = (call: Entry): boolean => call.name === "ask_supervisor" || isMessageAsk(call);

const isTaskEntry = (entry: Entry): boolean => entry.type === "custom" && entry.customType === "factory-task";

/**
 * The ms the agent waited on another party, never on the model: a subagent's call (`startsSubagent`) until its result, a question
 * (`asksQuestion`) until the next user message. The questions of a task's session are left out: the task's
 * `waiting_answer` time counts those that pause it, added by the table's assembly.
 */
function waitingOnOthersMs(entries: readonly Entry[]): number {
  const subagentCallsAt = new Map<string, number>();
  const areQuestionsCounted = !entries.some(isTaskEntry);
  let questionAt: number | null = null;
  let waitedMs = 0;
  for (const entry of entries) {
    const entryAt = Date.parse(String(entry.timestamp));
    const assistant = messageOf(entry, "assistant");
    for (const call of assistant === null ? [] : toolCalls(assistant)) {
      if (startsSubagent(call)) subagentCallsAt.set(String(call.id), entryAt);
      if (areQuestionsCounted && asksQuestion(call)) questionAt ??= entryAt;
    }
    const resultCallId = String(messageOf(entry, "toolResult")?.toolCallId);
    const subagentCallAt = subagentCallsAt.get(resultCallId);
    if (subagentCallAt !== undefined) {
      waitedMs += Math.max(0, entryAt - subagentCallAt);
      subagentCallsAt.delete(resultCallId);
    }
    if (questionAt !== null && messageOf(entry, "user") !== null) {
      waitedMs += Math.max(0, entryAt - questionAt);
      questionAt = null;
    }
  }
  return waitedMs;
}

/** The ms the session's agent spent in model calls and in tool calls, parallel calls counted once; both null without a model call. */
export function sessionTime(entries: readonly Entry[]): Pick<CoderTime, "modelMs" | "toolsMs"> {
  const openCalls = new Set<string>();
  let modelMs = 0;
  let toolsMs = 0;
  let hasModelCall = false;
  let previousAt: number | null = null;
  for (const entry of entries) {
    // A state change ends the turn: a call it cut off never gets its result.
    if (entry.type === "custom" && entry.customType === "factory-state") openCalls.clear();
    if (entry.type !== "message" || !isRecord(entry.message)) continue;
    const entryAt = Date.parse(String(entry.timestamp));
    const sincePreviousMs = Math.max(0, entryAt - (previousAt ?? entryAt));
    previousAt = entryAt;
    const assistant = messageOf(entry, "assistant");
    if (openCalls.size > 0) toolsMs += sincePreviousMs;
    else if (assistant !== null) modelMs += streamedMs(assistant, entryAt) ?? sincePreviousMs;
    if (assistant !== null) {
      hasModelCall = true;
      for (const call of toolCalls(assistant)) openCalls.add(String(call.id));
    }
    const result = messageOf(entry, "toolResult");
    if (result !== null) openCalls.delete(String(result.toolCallId));
  }
  return hasModelCall ? { modelMs, toolsMs } : { modelMs: null, toolsMs: null };
}

/** The ms from the message's own start to its entry's end; null when it carries no earlier start. */
function streamedMs(assistant: Entry, endedAt: number): number | null {
  const { timestamp } = assistant;
  return typeof timestamp === "number" && timestamp < endedAt ? endedAt - timestamp : null;
}

/** The rounds of a task's session with their times and the cost of their model calls. */
export function sessionRounds(entries: readonly Entry[]): CoderTime["rounds"] {
  const rounds: (Omit<CoderTime["rounds"][number], "cost"> & { costs: (number | null)[] })[] = [];
  for (const entry of entries) {
    const at = String(entry.timestamp);
    const current = rounds.at(-1);
    if (entry.type === "custom" && entry.customType === "factory-round") {
      if (current !== undefined) current.endedAt = at;
      const { round, trigger } = entry.data as Pick<CoderTime["rounds"][number], "round" | "trigger">;
      rounds.push({ round, trigger, startedAt: at, endedAt: null, costs: [] });
    }
    if (current === undefined) continue;
    if (entry.type === "custom" && entry.customType === "factory-state") {
      const { state } = entry.data as { state: string };
      current.endedAt = FINAL_STATES.includes(state) ? at : null;
    }
    const usage = callUsage(entry);
    // Only a failed turn of a thread has an error without usage: what it cost is unknown.
    const isUnknownCost = usage === null && messageOf(entry, "assistant")?.stopReason === "error";
    if (usage !== null || isUnknownCost) current.costs.push(usage?.cost ?? null);
  }
  return rounds.map(({ costs, ...round }) => ({ ...round, cost: costs.length === 0 ? null : sumAll(costs) }));
}

function emptyFigures(): SessionFigures {
  return {
    output: { total: 0, reasoning: 0, toolArguments: 0, text: 0 },
    input: { total: 0, cacheRead: 0, cacheWrite: 0, uncached: 0 },
    tools: {},
    failedCalls: 0,
    probes: 0,
    turns: 0,
    peakContext: 0,
    waitingMs: 0,
  };
}

function addCallUsage(figures: SessionFigures, usage: Entry): void {
  const { input, output } = figures;
  const requestInput = count(usage.input) + count(usage.cacheRead) + count(usage.cacheWrite);
  output.total += count(usage.output);
  output.reasoning += count(usage.reasoning);
  input.uncached += count(usage.input);
  input.cacheRead += count(usage.cacheRead);
  input.cacheWrite += count(usage.cacheWrite);
  input.total += requestInput;
  figures.peakContext = Math.max(figures.peakContext, requestInput);
}

function addAssistantMessage(figures: SessionFigures, assistant: Entry): void {
  figures.turns += 1;
  for (const call of toolCalls(assistant)) {
    const argumentTokens = estimatedTokens(JSON.stringify(call.arguments ?? {}));
    const use = toolUse(figures.tools, String(call.name));
    use.calls += 1;
    use.outTokens += argumentTokens;
    figures.output.toolArguments += argumentTokens;
  }
}

function addToolResult(figures: SessionFigures, result: Entry): void {
  const toolName = String(result.toolName);
  const text = resultText(result);
  toolUse(figures.tools, toolName).inTokens += estimatedTokens(text);
  if (result.isError !== true) return;
  if (isProbe(toolName, text)) figures.probes = (figures.probes ?? 0) + 1;
  else if (!isCommandExitResult(toolName, text)) figures.failedCalls += 1;
}

/** The output tokens of the model calls before the first call that changes a file (its own excluded); all of them without one. */
export function outputBeforeFirstFileChange(entries: readonly Entry[]): number {
  let output = 0;
  for (const entry of entries) {
    const assistant = messageOf(entry, "assistant");
    const changesFile = assistant !== null && toolCalls(assistant).some((call) => FILE_CHANGE_TOOLS.includes(String(call.name)));
    if (changesFile) break;
    const usage = modelCall(entry)?.usage;
    if (isRecord(usage)) output += count(usage.output);
  }
  return output;
}

/** Several agents' figures as one, `peakContext` the largest; null for none. */
export function sumFigures(figures: readonly SessionFigures[]): SessionFigures | null {
  if (figures.length === 0) return null;
  const sum = emptyFigures();
  for (const part of figures) {
    for (const key of ["total", "reasoning", "toolArguments", "text"] as const) sum.output[key] += part.output[key];
    for (const key of ["total", "cacheRead", "cacheWrite", "uncached"] as const) sum.input[key] += part.input[key];
    for (const [name, use] of Object.entries(part.tools)) {
      const summed = toolUse(sum.tools, name);
      summed.calls += use.calls;
      summed.outTokens += use.outTokens;
      summed.inTokens += use.inTokens;
    }
    sum.failedCalls += part.failedCalls;
    sum.probes = (sum.probes ?? 0) + (part.probes ?? 0);
    sum.turns += part.turns;
    sum.peakContext = Math.max(sum.peakContext, part.peakContext);
    sum.waitingMs += part.waitingMs;
  }
  return sum;
}
