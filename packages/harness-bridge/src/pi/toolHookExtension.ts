// Pi extension of the Pi engine: puts each gated tool call of a session created with `beforeTool` to the service and
// lets it run only when the service answers with an allowance.
// - Pi loads it by absolute path (`--extension`) into the Pi processes of gated sessions only (`launch.ts`); it awaits
//   the `tool_call` handler without a time limit before every tool runs (built-ins, `mcp__*`, extension tools)
// - A codemode script's calls (nested calls) reach the handler as any call does, with `parentToolCallId` naming the
//   script's call; the request passes it on, so each nested call is decided on its own
// - Gated: every call except Pi's read-only built-ins, and those `alsoTools` names. `alsoTools` is read at load from
//   the environment variable `ALSO_TOOLS_VARIABLE` (a JSON array of tool names); an unreadable value gates every call
// - The ask is one `input` dialog titled `TOOL_APPROVAL_TITLE` whose placeholder is the JSON of `ToolApprovalRequest`;
//   the service (`service/toolHooks.ts`) takes it as a tool call to decide, never as a user dialog, and answers the
//   JSON of `ToolApprovalAnswer` as the dialog's value
// - An allowance with `input` replaces the call's whole input, in place as Pi has a `tool_call` handler change it
// - Fails closed: anything but an allowance blocks the call with a one-line reason, which Pi hands to the model as the
//   tool's error: a denial, a cancelled ask (the turn ended), an unreadable answer and an ask that failed. A service
//   that is gone never answers: the call waits until Pi exits with its stdin
// - Self-contained: Pi loads it outside this package's module graph, so it imports nothing and declares the few Pi
//   extension API shapes it uses itself
/** The title of the approval dialog: how the service tells it apart from a real extension dialog. */
export const TOOL_APPROVAL_TITLE = "harness-bridge: decide tool call";
/** The environment variable holding the JSON array of `alsoTools`. */
export const ALSO_TOOLS_VARIABLE = "HARNESS_BRIDGE_ALSO_TOOLS";
/** Pi's built-in tools that write nothing: gated only when `alsoTools` names them. */
export const READ_ONLY_BUILTIN_TOOLS: ReadonlySet<string> = new Set(["read", "grep", "find", "ls"]);

const CANCELLED_REASON = "Tool call not approved: its approval request was cancelled";
const UNREADABLE_ANSWER_REASON = "Tool call not approved: the approval answer was unreadable";
const FAILED_ASK_REASON = "Tool call not approved: its approval could not be asked";

/** `parentToolCallId`: set on a nested call, the id of the call whose tool made it. */
export type ToolApprovalRequest = { toolCallId: string; toolName: string; input: unknown; parentToolCallId?: string };
export type ToolApprovalAnswer = { allow: true; input?: unknown } | { allow: false; reason: string };

/** The part of Pi's extension API this extension uses. */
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

/** Blocks the call unless `answer` allows it; an allowance's `input` replaces the content of the call's `input`. */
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
