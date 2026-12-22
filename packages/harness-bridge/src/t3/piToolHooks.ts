// The Pi part of `beforeTool` on the t3 fork: how a pi-bare session is gated and how its approval requests look.
// - A session created with `beforeTool` gets the shipped extension (`toolHookExtension.ts`) in its `extras.pi.extensions`
//   and its `alsoTools` as a file in its agent dir (`extras.pi.agentDirFiles`), added to the consumer's own extras.
//   Limit: a fork before commit c77d1ced17 drops `agentDirFiles` silently, so `alsoTools` has no effect there
// - The extension asks through Pi's `input` dialog, which reaches the fork as a `user_input_request` turn item with one
//   question; an item titled `TOOL_APPROVAL_TITLE` is an approval request, never a dialog: `dialogs.ts`, `events.ts`
//   and `transcriptItems.ts` hide it from `pendingDialogs`, `dialog.*` events and the transcript
// - The question holds the call (Pi's tool call id = the transcript's `callId`, tool name, full input); the answer is
//   the decision's JSON keyed by the question's id, since the fork rejects `feedback` on Pi requests
// - What a Pi tool writes: `write` and `edit` their `path`, the read-only built-ins nothing, every other tool (bash, MCP,
//   extension tools) targets that cannot be derived
// Works with `runHooks.ts` (decides and answers through here), `dialogs.ts` (the respond command) and `engine.ts`.
import { fileURLToPath } from "node:url";

import { EngineError, type AgentDefinition, type Json, type ToolDecision } from "harness-bridge";

import { isOpenDialogItem, respondToRuntimeRequest, type T3DialogItem } from "./dialogs";
import type { WriteTarget } from "./runHooks";
import {
  ALSO_TOOLS_FILE,
  READ_ONLY_BUILTIN_TOOLS,
  TOOL_APPROVAL_TITLE,
  type AlsoToolsConfig,
  type ToolApprovalAnswer,
  type ToolApprovalRequest,
} from "./toolHookExtension";
import type { T3TurnItem } from "./transcriptItems";
import type { Wire } from "./wire";

const TOOL_HOOK_EXTENSION_PATH = fileURLToPath(new URL("./toolHookExtension.ts", import.meta.url));
/** Pi's tools that write the file their `path` names. */
const PATH_WRITING_TOOLS: ReadonlySet<string> = new Set(["write", "edit"]);

type UserInputItem = Extract<T3DialogItem, { type: "user_input_request" }>;

/** An open approval request of the extension, with the call it asks for. */
export type PiToolApproval = {
  requestId: string;
  questionId: string;
  runId: string | null;
  call: ToolApprovalRequest;
};

/** `agent` with the tool hook extension and its `alsoTools` file added to its Pi extras. */
export function withPiToolGate(agent: AgentDefinition, alsoTools: string[]): AgentDefinition {
  const extras = agent.extras ?? {};
  if (!isJsonObject(extras)) {
    throw new EngineError("invalid_input", `Pi extras must be an object to gate tool calls, got ${JSON.stringify(extras)}`);
  }
  const extensions = extras.extensions ?? [];
  if (!Array.isArray(extensions)) {
    throw new EngineError("invalid_input", `extras.extensions must be a list of paths, got ${JSON.stringify(extensions)}`);
  }
  const alsoToolsConfig: AlsoToolsConfig = { alsoTools };
  const existingAgentDirFiles = extras.agentDirFiles ?? {};
  if (!isJsonObject(existingAgentDirFiles)) {
    throw new EngineError(
      "invalid_input",
      `extras.agentDirFiles must be an object of file contents, got ${JSON.stringify(existingAgentDirFiles)}`,
    );
  }
  const agentDirFiles = {
    ...existingAgentDirFiles,
    [ALSO_TOOLS_FILE]: JSON.stringify(alsoToolsConfig),
  };
  return { ...agent, extras: { ...extras, extensions: [...extensions, TOOL_HOOK_EXTENSION_PATH], agentDirFiles } };
}

/** Whether a fork turn item shows an approval request of the extension, open or ended. */
export function isPiToolApprovalItem(item: T3TurnItem): item is UserInputItem {
  return item.type === "user_input_request" && item.title === TOOL_APPROVAL_TITLE;
}

/** The open approval request `item` shows; `undefined` for any other item. */
export function piToolApprovalOf(item: T3TurnItem): PiToolApproval | undefined {
  if (!isPiToolApprovalItem(item) || !isOpenDialogItem(item)) return undefined;
  const [question] = item.questions;
  if (question === undefined) {
    throw new EngineError("unavailable", `The fork's approval request item ${item.id} holds no question`);
  }
  const call = JSON.parse(question.question) as ToolApprovalRequest;
  return { requestId: item.requestId, questionId: question.id, runId: item.runId, call };
}

/** What the Pi tool `name` writes, before its path is resolved. */
export function piWriteTargetOf(name: string, input: Json): WriteTarget {
  if (READ_ONLY_BUILTIN_TOOLS.has(name)) return "none";
  if (!PATH_WRITING_TOOLS.has(name)) return "unknown";
  return { path: isJsonObject(input) ? input.path : undefined };
}

/** Hands `decision` to the extension waiting on `approval`. */
export async function answerPiToolApproval(
  wire: Wire,
  threadId: string,
  approval: PiToolApproval,
  decision: ToolDecision,
): Promise<void> {
  const answer: ToolApprovalAnswer = decision;
  const answers = { [approval.questionId]: JSON.stringify(answer) };
  await respondToRuntimeRequest(wire, threadId, approval.requestId, { answers });
}

function isJsonObject(value: Json | undefined): value is { [key: string]: Json } {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
