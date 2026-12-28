// Pi extension that asks the service before a gated tool call runs: every call but Pi's read-only built-ins, unless
// `alsoTools` names them too. Anything but an allowance blocks the call.
// Loaded from a copy, so it may import packages but no file of this project.

/** Tells the service this dialog apart from a real extension dialog. */
export const TOOL_APPROVAL_TITLE = "harness-bridge: decide tool call";
/** Holds `alsoTools` as a JSON array of tool names; an unreadable value gates every call. */
export const ALSO_TOOLS_VARIABLE = "HARNESS_BRIDGE_ALSO_TOOLS";
export const READ_ONLY_BUILTIN_TOOLS: ReadonlySet<string> = new Set(["read", "grep", "find", "ls"]);

const CANCELLED_REASON = "Tool call not approved: its approval request was cancelled";
const UNREADABLE_ANSWER_REASON = "Tool call not approved: the approval answer was unreadable";
const FAILED_ASK_REASON = "Tool call not approved: its approval could not be asked";

/** `parentToolCallId` is set on a call that another call's tool made. */
export type ToolApprovalRequest = { toolCallId: string; toolName: string; input: unknown; parentToolCallId?: string };
export type ToolApprovalAnswer = { allow: true; input?: unknown } | { allow: false; reason: string };

export type ToolHookExtensionApi = {
  on(event: "tool_call", handler: (event: ToolCallEvent, context: ToolCallContext) => Promise<ToolCallBlock | undefined>): void;
};
type ToolCallEvent = { toolCallId: string; toolName: string; input: unknown; parentToolCallId?: string };
type ToolCallContext = {
  ui: { input(title: string, placeholder?: string, options?: { signal?: AbortSignal }): Promise<string | undefined> };
  signal?: AbortSignal;
};
type ToolCallBlock = { block: true; reason: string };

export default function toolHookExtension(pi: ToolHookExtensionApi): void {
  const alsoTools = readAlsoTools();
  pi.on("tool_call", async (event, context) => {
    const isGated = alsoTools === "every tool" || !READ_ONLY_BUILTIN_TOOLS.has(event.toolName) || alsoTools.has(event.toolName);
    if (!isGated) return undefined;
    const { toolCallId, toolName, input, parentToolCallId } = event;
    const request: ToolApprovalRequest = { toolCallId, toolName, input, parentToolCallId };
    try {
      const answer = await context.ui.input(TOOL_APPROVAL_TITLE, JSON.stringify(request), { signal: context.signal });
      return applyDecision(answer, input);
    } catch (error) {
      return { block: true, reason: oneLine(`${FAILED_ASK_REASON}: ${error instanceof Error ? error.message : String(error)}`) };
    }
  });
}

function readAlsoTools(): Set<string> | "every tool" {
  const configured = process.env[ALSO_TOOLS_VARIABLE];
  if (configured === undefined) return new Set();
  try {
    const names: unknown = JSON.parse(configured);
    const isNameList = Array.isArray(names) && names.every((name) => typeof name === "string");
    return isNameList ? new Set(names) : "every tool";
  } catch {
    return "every tool";
  }
}

/** An allowance's `input` replaces the content of `input` in place, as Pi expects of a `tool_call` handler. */
function applyDecision(answer: string | undefined, input: unknown): ToolCallBlock | undefined {
  if (answer === undefined) return { block: true, reason: CANCELLED_REASON };
  const decision = parsedAnswer(answer);
  if (decision === undefined) return { block: true, reason: UNREADABLE_ANSWER_REASON };
  if (!decision.allow) return { block: true, reason: oneLine(decision.reason) };
  if (decision.input === undefined) return undefined;
  if (!isRecord(input) || !isRecord(decision.input)) return { block: true, reason: UNREADABLE_ANSWER_REASON };
  for (const name of Object.keys(input)) delete input[name];
  Object.assign(input, decision.input);
  return undefined;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parsedAnswer(answer: string): ToolApprovalAnswer | undefined {
  try {
    const decision = JSON.parse(answer) as ToolApprovalAnswer;
    const isReadable = decision.allow === true || (decision.allow === false && typeof decision.reason === "string");
    return isReadable ? decision : undefined;
  } catch {
    return undefined;
  }
}

function oneLine(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}
