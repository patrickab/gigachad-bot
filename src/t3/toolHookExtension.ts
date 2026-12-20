// Pi extension shipped with harness-bridge: asks the t3 adapter to decide each gated tool call of a bare Pi session.
// - Pi loads it from this file's absolute path (`--extension`): the t3 adapter adds it to the definition of a session
//   created with `beforeTool` (`piToolHooks.ts`)
// - Every `tool_call` except Pi's read-only built-ins asks once; a read-only built-in asks only when `alsoTools` names it.
//   `alsoTools` is read at load from `ALSO_TOOLS_FILE` in Pi's agent dir (`PI_CODING_AGENT_DIR`, which Pi sets from
//   `--agent-dir`); without the file no read-only built-in asks
// - The ask is one `input` dialog titled `TOOL_APPROVAL_TITLE` whose placeholder is the JSON of `ToolApprovalRequest`:
//   Pi's tool call id, tool name and full input. The fork shows it as a `user_input_request` whose question is that
//   JSON, untruncated, and returns the adapter's answer verbatim as the dialog's value
// - The answer is the JSON of `ToolApprovalAnswer` (the contract's `ToolDecision`). Anything but an allowance blocks
//   the call with a one-line reason, which Pi hands to the model as the tool's error: a denial, a cancelled request
//   (the run ended or was interrupted) and an unreadable answer
// - Self-contained: Pi loads it outside this package's module graph, so it imports Node built-ins only and declares
//   the few Pi extension API shapes it uses itself
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

/** The title of the approval dialog: how the adapter tells it apart from a real extension dialog. */
export const TOOL_APPROVAL_TITLE = "harness-bridge: decide tool call";
/** The file in Pi's agent dir holding `AlsoToolsConfig`. */
export const ALSO_TOOLS_FILE = "harness-bridge-tool-hooks.json";
/** Pi's built-in tools that write nothing: they ask only when named in `alsoTools`. */
export const READ_ONLY_BUILTIN_TOOLS: ReadonlySet<string> = new Set(["read", "grep", "find", "ls"]);

const CANCELLED_REASON = "Tool call not approved: its approval request was cancelled";
const UNREADABLE_ANSWER_REASON = "Tool call not approved: the approval answer was unreadable";

export type AlsoToolsConfig = { alsoTools: string[] };
export type ToolApprovalRequest = { toolCallId: string; toolName: string; input: unknown };
export type ToolApprovalAnswer = { allow: true } | { allow: false; reason: string };

/** The part of Pi's extension API this extension uses. */
export type ToolHookExtensionApi = {
  on(event: "tool_call", handler: (event: ToolCallEvent, context: ToolCallContext) => Promise<ToolCallBlock | undefined>): void;
};
type ToolCallEvent = { toolCallId: string; toolName: string; input: unknown };
type ToolCallContext = {
  ui: { input(title: string, placeholder?: string, options?: { signal?: AbortSignal }): Promise<string | undefined> };
  signal?: AbortSignal;
};
type ToolCallBlock = { block: true; reason: string };

export default function toolHookExtension(pi: ToolHookExtensionApi): void {
  const alsoTools = new Set(readAlsoTools());
  pi.on("tool_call", async (event, context) => {
    const isAsking = !READ_ONLY_BUILTIN_TOOLS.has(event.toolName) || alsoTools.has(event.toolName);
    if (!isAsking) return undefined;
    const request: ToolApprovalRequest = { toolCallId: event.toolCallId, toolName: event.toolName, input: event.input };
    const answer = await context.ui.input(TOOL_APPROVAL_TITLE, JSON.stringify(request), { signal: context.signal });
    if (answer === undefined) return { block: true, reason: CANCELLED_REASON };
    const decision = parsedAnswer(answer);
    if (decision === undefined) return { block: true, reason: UNREADABLE_ANSWER_REASON };
    return decision.allow ? undefined : { block: true, reason: oneLine(decision.reason) };
  });
}

function readAlsoTools(): string[] {
  const agentDirectory = process.env.PI_CODING_AGENT_DIR;
  if (agentDirectory === undefined) return [];
  const configPath = join(agentDirectory, ALSO_TOOLS_FILE);
  if (!existsSync(configPath)) return [];
  return (JSON.parse(readFileSync(configPath, "utf8")) as AlsoToolsConfig).alsoTools;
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
