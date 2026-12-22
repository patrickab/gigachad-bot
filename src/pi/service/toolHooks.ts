// Operation group of `beforeTool` run hooks (capability `toolHooks`): which sessions are gated, and the tool calls
// their Pi processes wait on until a client decides them.
// - A session is gated when `createSession` gets a `toolGate` (from the client's `runHooks.ts`): `sessions.ts` stores
//   it with the setup under the writer lock, before the session is announced, and it stays for the session's life:
//   stored in `<stateDir>/tool-gates/<id>.json` (written by rename), so every Pi process the session starts later
//   (after an idle close, a crash, `setAgent` or a service restart) loads the tool hook extension (`liveSession.ts`,
//   `launch.ts`). A session without a gate file is never gated
// - A gated call reaches the service as the extension's `input` dialog titled `TOOL_APPROVAL_TITLE`
//   (`../toolHookExtension.ts`) from a gated `LiveSession`; it is a waiting call here, never a dialog (`dialogs.ts`
//   skips it through `isToolApprovalRequest`), and lives in the service's memory only
// - `next` long-polls a session's oldest waiting call that the caller is not deciding already; it answers `null` after
//   `LONG_POLL_MS` or at the service's stop, so a poll of a closed connection ends within that bound. Nobody tracks
//   who holds a hook: a call waits, undecided and not run, until some connection decides it, also one that attaches
//   after the one holding the hook was closed or lost
// - `decide` hands the decision to the waiting extension as the dialog's value; a call decided already, cancelled or
//   gone rejects `not_found`. A call ends undecided, its tool not run, when its turn ends (Pi is told it is
//   cancelled) or its Pi process exits. A session's deletion removes its gate file and drops its waiting calls
// - `writes` of a call: `write` and `edit` their `path` as Pi resolves them (`~`, `~/` and
//   `file://` URLs expanded, a relative path against the session's workspace; `@` is kept), Pi's read-only
//   built-ins nothing, the codemode call itself nothing (a script writes only through its nested calls, each put to
//   the hook on its own), every other tool (bash, MCP, extension tools) "unknown"
// - A codemode script's nested call carries `parentCallId`, the script call's id, from the extension's request; a
//   call the agent made itself has none
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; builds on `sessions.ts` (sessions, turn ends, new live
// sessions) and `liveSession.ts` (Pi's events, the active turn, `send`).
import { rmSync } from "node:fs";
import { homedir } from "node:os";
import { isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { EngineError, type Json, type SessionId, type ToolCallRequest, type ToolDecision } from "harness-bridge";

import { readFileUnlessMissing, writeFileByRename } from "../files";
import { encodeTurnId } from "../ids";
import type { ToolGate } from "../launch";
import type { PiRecord } from "../piProcess";
import {
  READ_ONLY_BUILTIN_TOOLS,
  TOOL_APPROVAL_TITLE,
  type ToolApprovalAnswer,
  type ToolApprovalRequest,
} from "../toolHookExtension";
import type { LiveSession } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";

/** The service methods `runHooks.ts` calls for `beforeTool`. */
export const TOOL_HOOK_METHODS = {
  isGated: "toolHooks.isGated",
  nextCall: "toolHooks.next",
  decide: "toolHooks.decide",
} as const;

export type IsGatedInput = { id: SessionId };

/** `deciding`: the request ids of the calls the caller is deciding now, which it is not offered again. */
export type NextCallInput = { id: SessionId; deciding: string[] };

/** A call waiting for its decision; `null` when none came within the long poll. */
export type NextCall = { requestId: string; call: ToolCallRequest } | null;

export type DecideInput = { requestId: string; decision: ToolDecision };

const LONG_POLL_MS = 10_000;
/** Pi's tools that write the file their `path` names. */
const PATH_WRITING_TOOLS: ReadonlySet<string> = new Set(["write", "edit"]);
/** Pi's codemode tool: its script's calls are gated one by one, so the script's own call writes nothing. */
const CODEMODE_TOOL = "codemode";

/** A call the extension waits on, by the request id the service gave it. */
type WaitingCall = { requestId: string; call: ToolCallRequest; live: LiveSession; piRequestId: string; turnKey: string };

const toolHooks: OperationGroup = {
  capabilities: ["toolHooks"],
  methods: Object.values(TOOL_HOOK_METHODS),
  register: ({ service, sessions }) => {
    const gates = new ToolGates(service, sessions);
    service.registerMethod(TOOL_HOOK_METHODS.isGated, (input: IsGatedInput) => gates.isGated(input.id));
    service.registerMethod(TOOL_HOOK_METHODS.nextCall, (input: NextCallInput) => gates.next(input));
    service.registerMethod(TOOL_HOOK_METHODS.decide, (input: DecideInput) => gates.decide(input));
  },
};

export default toolHooks;

/** Whether `event` of `live` is the tool hook extension asking for a decision, not a dialog for the user. */
export function isToolApprovalRequest(live: LiveSession, event: PiRecord): boolean {
  const isApprovalDialog = event.type === "extension_ui_request" && event.method === "input" && event.title === TOOL_APPROVAL_TITLE;
  return isApprovalDialog && live.toolGate !== undefined;
}

/** The session's stored tool gate; `undefined` for a session created without `beforeTool`. */
export async function readToolGate(stateDir: string, id: SessionId): Promise<ToolGate | undefined> {
  const content = await readFileUnlessMissing(toolGateFile(stateDir, id));
  return content === undefined ? undefined : (JSON.parse(content) as ToolGate);
}

function toolGateFile(stateDir: string, id: SessionId): string {
  return join(stateDir, "tool-gates", `${encodeURIComponent(id)}.json`);
}

/** Writes the gate by rename, so a Pi process start reads all of it or none. */
export async function writeToolGate(stateDir: string, id: SessionId, gate: ToolGate): Promise<void> {
  await writeFileByRename(toolGateFile(stateDir, id), JSON.stringify(gate));
}

class ToolGates {
  /** In the order Pi asked them. */
  private readonly waitingCalls = new Map<string, WaitingCall>();
  private wakeWaiters: (() => void)[] = [];

  constructor(
    private readonly api: ServiceApi,
    private readonly sessions: Sessions,
  ) {
    sessions.onLiveSessionStarted((live) => {
      live.observe((event) => this.takePiEvent(live, event));
      void live.exited.then(() => this.dropCallsOf(live));
    });
    sessions.onTurnEnded((id) => this.cancelCallsOfEndedTurns(id));
    api.onStop(() => this.wake());
    sessions.onSessionDeleted((id) => this.forgetSession(id));
  }

  async isGated(id: SessionId): Promise<boolean> {
    await this.sessions.getSession(id);
    return (await readToolGate(this.api.stateDir, id)) !== undefined;
  }

  async next(input: NextCallInput): Promise<NextCall> {
    await this.sessions.getSession(input.id);
    const offered = this.firstWaitingCall(input) ?? (await this.nextArrival().then(() => this.firstWaitingCall(input)));
    return offered === undefined ? null : { requestId: offered.requestId, call: offered.call };
  }

  decide(input: DecideInput): void {
    const waiting = this.waitingCalls.get(input.requestId);
    if (waiting === undefined) throw new EngineError("not_found", `No tool call waits on request ${input.requestId}`);
    this.waitingCalls.delete(input.requestId);
    this.answer(waiting.live, waiting.piRequestId, input.decision);
  }

  private firstWaitingCall(input: NextCallInput): WaitingCall | undefined {
    const deciding = new Set(input.deciding);
    return [...this.waitingCalls.values()].find((waiting) => waiting.call.session === input.id && !deciding.has(waiting.requestId));
  }

  /** Resolves at the next call's arrival, the service's stop or after `LONG_POLL_MS`. */
  private nextArrival(): Promise<void> {
    const arrived = Promise.withResolvers<void>();
    this.wakeWaiters.push(arrived.resolve);
    const timeout = setTimeout(arrived.resolve, LONG_POLL_MS);
    return arrived.promise.finally(() => {
      clearTimeout(timeout);
      this.wakeWaiters = this.wakeWaiters.filter((wake) => wake !== arrived.resolve);
    });
  }

  private wake(): void {
    for (const wake of this.wakeWaiters.splice(0)) wake();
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
    const requestId = JSON.stringify([live.id, piRequestId]);
    this.waitingCalls.set(requestId, { requestId, call, live, piRequestId, turnKey });
    this.wake();
  }

  private answer(live: LiveSession, piRequestId: string, answer: ToolApprovalAnswer): void {
    live.send({ type: "extension_ui_response", id: piRequestId, value: JSON.stringify(answer) });
  }

  /** Called as a turn of `id` stops running: the calls its turn asked no longer run. */
  private cancelCallsOfEndedTurns(id: SessionId): void {
    const runningKey = this.sessions.runningTurnOf(id)?.key;
    for (const waiting of [...this.waitingCalls.values()]) {
      const isOfEndedTurn = waiting.call.session === id && waiting.turnKey !== runningKey;
      if (!isOfEndedTurn) continue;
      this.waitingCalls.delete(waiting.requestId);
      waiting.live.send({ type: "extension_ui_response", id: waiting.piRequestId, cancelled: true });
    }
  }

  /** Called under the deleted session's lock, its Pi process gone: no event may be appended for it here. */
  private forgetSession(id: SessionId): void {
    rmSync(toolGateFile(this.api.stateDir, id), { force: true });
    for (const waiting of [...this.waitingCalls.values()]) {
      if (waiting.call.session === id) this.waitingCalls.delete(waiting.requestId);
    }
    this.wake();
  }

  private dropCallsOf(live: LiveSession): void {
    for (const waiting of [...this.waitingCalls.values()]) {
      if (waiting.live === live) this.waitingCalls.delete(waiting.requestId);
    }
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

/** The contract's `writes` of Pi's tool `name` called with `input`, a relative path resolved against `workspace`. */
function writesOf(name: string, input: Json, workspace: string): string[] | "unknown" {
  if (READ_ONLY_BUILTIN_TOOLS.has(name) || name === CODEMODE_TOOL) return [];
  if (!PATH_WRITING_TOOLS.has(name)) return "unknown";
  const path = isJsonObject(input) ? input.path : undefined;
  if (typeof path !== "string" || path === "") return "unknown";
  try {
    const expanded = expandPiPath(path);
    return [isAbsolute(expanded) ? resolve(expanded) : resolve(workspace, expanded)];
  } catch {
    return "unknown"; // a malformed `file://` URL: Pi's tool fails on it too
  }
}

/** Pi's tool-path expansion: `~`, `~/` and `file://` URLs (Pi's `normalizePath`); nothing else, `@` included. */
function expandPiPath(path: string): string {
  if (path === "~") return homedir();
  if (path.startsWith("~/")) return join(homedir(), path.slice(2));
  if (path.startsWith("file://")) return fileURLToPath(path);
  return path;
}

function isJsonObject(value: Json): value is { [key: string]: Json } {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
