// Operation group of `beforeTool` hooks: which sessions have one, and the tool calls that wait until a client decides
// them. A call no client decides does not run; it waits until its turn or its Pi process ends.
import { rmSync } from "node:fs";
import { isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import type { Json, SessionId, ToolCallRequest, ToolDecision } from "harness-bridge";

import { readFileUnlessMissing, writeFileByRename } from "../../files";
import { encodeTurnId } from "../ids";
import type { PiRecord } from "../piProcess";
import {
  READ_ONLY_BUILTIN_TOOLS,
  TOOL_APPROVAL_TITLE,
  type ToolApprovalAnswer,
  type ToolApprovalRequest,
} from "../toolHookExtension";
import { OPERATIONS, TOOL_HOOK_METHODS, type NextAskInput, type ToolCallAsk, type ToolGate } from "../wire/operations";
import { expandHome } from "../../places/expandHome";
import { isPlainObject } from "../../values";
import type { LiveSession } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import { WaitingAsks } from "./waitingAsks";

/** Pi's tools that write the file their `path` names. */
const PATH_WRITING_TOOLS: ReadonlySet<string> = new Set(["write", "edit"]);
/** Pi's codemode tool: each call of its script is gated on its own, so the script itself writes nothing. */
const CODEMODE_TOOL = "codemode";

const toolHooks: OperationGroup = {
  ...OPERATIONS.toolHooks,
  register: ({ service, sessions }) => {
    const gates = new ToolGates(service, sessions);
    service.registerMethod(TOOL_HOOK_METHODS.isGated, (input) => gates.isGated(input.id));
    service.registerMethod(TOOL_HOOK_METHODS.nextCall, (input) => gates.next(input));
    service.registerMethod(TOOL_HOOK_METHODS.decide, (input) => gates.decide(input));
  },
};

export default toolHooks;

/** Whether `event` asks for a tool decision, so it is no dialog for the user. */
export function isToolApprovalRequest(live: LiveSession, event: PiRecord): boolean {
  const isApprovalDialog = event.type === "extension_ui_request" && event.method === "input" && event.title === TOOL_APPROVAL_TITLE;
  return isApprovalDialog && live.toolGate !== undefined;
}

/** `undefined` for a session created without `beforeTool`. */
export async function readToolGate(stateDir: string, id: SessionId): Promise<ToolGate | undefined> {
  const content = await readFileUnlessMissing(toolGateFile(stateDir, id));
  return content === undefined ? undefined : (JSON.parse(content) as ToolGate);
}

function toolGateFile(stateDir: string, id: SessionId): string {
  return join(stateDir, "tool-gates", `${encodeURIComponent(id)}.json`);
}

export async function writeToolGate(stateDir: string, id: SessionId, gate: ToolGate): Promise<void> {
  await writeFileByRename(toolGateFile(stateDir, id), JSON.stringify(gate));
}

class ToolGates {
  private readonly waitingCalls: WaitingAsks<{ call: ToolCallRequest }>;

  constructor(
    private readonly api: ServiceApi,
    private readonly sessions: Sessions,
  ) {
    this.waitingCalls = new WaitingAsks(api, sessions, "tool call");
    sessions.onLiveSessionStarted((live) => live.observe((event) => this.takePiEvent(live, event)));
    // Runs under the deleted session's lock: append no event for the session here
    sessions.onSessionDeleted((id) => rmSync(toolGateFile(api.stateDir, id), { force: true }));
  }

  async isGated(id: SessionId): Promise<boolean> {
    await this.sessions.getSession(id);
    return (await readToolGate(this.api.stateDir, id)) !== undefined;
  }

  async next(input: NextAskInput): Promise<ToolCallAsk | null> {
    await this.sessions.getSession(input.id);
    return this.waitingCalls.next(input);
  }

  decide(input: { requestId: string; decision: ToolDecision }): void {
    const { live, piRequestId } = this.waitingCalls.take(input.requestId);
    this.answer(live, piRequestId, input.decision);
  }

  private takePiEvent(live: LiveSession, event: PiRecord): void {
    if (!isToolApprovalRequest(live, event)) return;
    const piRequestId = String(event.id);
    const turnKey = live.activeTurnKey;
    if (turnKey === null) return this.answer(live, piRequestId, { allow: false, reason: "No turn of the session is running" });
    const approval = approvalRequestOf(event);
    if (approval === undefined) return this.answer(live, piRequestId, { allow: false, reason: "The approval request was unreadable" });
    const input = (approval.input ?? null) as Json;
    const parentCallId = approval.parentToolCallId;
    const call: ToolCallRequest = {
      session: live.id,
      turn: encodeTurnId(live.id, turnKey),
      callId: approval.toolCallId,
      ...(parentCallId === undefined ? {} : { parentCallId }),
      name: approval.toolName,
      input,
      writes: writesOf(approval.toolName, input, live.workspace),
    };
    this.waitingCalls.add({ live, piRequestId, turnKey, content: { call } });
  }

  private answer(live: LiveSession, piRequestId: string, answer: ToolApprovalAnswer): void {
    live.send({ type: "extension_ui_response", id: piRequestId, value: JSON.stringify(answer) });
  }
}

function approvalRequestOf(event: PiRecord): ToolApprovalRequest | undefined {
  try {
    const approval = JSON.parse(String(event.placeholder)) as Partial<ToolApprovalRequest> | null;
    const isParentReadable = approval?.parentToolCallId === undefined || typeof approval.parentToolCallId === "string";
    const isReadable = typeof approval?.toolCallId === "string" && typeof approval.toolName === "string" && isParentReadable;
    return isReadable ? (approval as ToolApprovalRequest) : undefined;
  } catch {
    return undefined;
  }
}

/** The files a call of Pi's tool `name` writes. */
function writesOf(name: string, input: Json, workspace: string): string[] | "unknown" {
  if (READ_ONLY_BUILTIN_TOOLS.has(name) || name === CODEMODE_TOOL) return [];
  if (!PATH_WRITING_TOOLS.has(name)) return "unknown";
  const path = isPlainObject(input) ? input.path : undefined;
  if (typeof path !== "string" || path === "") return "unknown";
  try {
    const expanded = expandPiPath(path);
    return [isAbsolute(expanded) ? resolve(expanded) : resolve(workspace, expanded)];
  } catch {
    return "unknown"; // a malformed `file://` URL: Pi's tool fails on it too
  }
}

/** Expands `~`, `~/` and `file://` URLs as Pi does, and nothing else: `@` stays. */
function expandPiPath(path: string): string {
  return path.startsWith("file://") ? fileURLToPath(path) : expandHome(path);
}
