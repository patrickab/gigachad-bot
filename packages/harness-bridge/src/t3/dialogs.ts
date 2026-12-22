// Extension dialogs of a t3 session (`pendingDialogs`, `answerDialog`, capability `dialogs`) and the one mapping of
// the fork's runtime requests to the contract's `DialogRequest`, which `events.ts` uses for its dialog events.
// - On the fork a dialog is a runtime request (`runtimeRequests` of the thread projection: id, status, decision) plus
//   its turn item, which carries the content: `approval_request` (Pi's confirm) or `user_input_request` (Pi's
//   select, input and editor, as one question). The request record names no thread: the contract's `requestId` is
//   the JSON of the thread id and the fork's request id, so `answerDialog` finds the session from it alone
// - What the fork's question shape loses of Pi's request, mapped as far as it carries it:
//   - Pi's `message` and `placeholder` share the question's text: a select reads it as `message`, an input as
//     `placeholder`; a text equal to the title reads as none
//   - select against input: a single-line input is the question whose only option is the fork's "Submit empty
//     value" entry, an editor (multiline input) the one with `initialAnswer`; every other question is a select
//   - an editor's empty prefill and none read alike (`null`); Pi's `timeout` is not carried (`timeoutMs` is `null`)
//   - the fork reports a timed out request as cancelled, so the outcome is never `timed_out`
// - Answers: a confirm becomes decision `accept` / `decline`, a value the answer keyed by the question's id,
//   `{ cancelled: true }` decision `cancel`; the fork then records the request `resolved` with that decision
// - Outcome of an ended request: `cancelled` for decision `cancel` or a request the fork cancelled or expired (an
//   interrupt, Pi's timeout), `answered` otherwise
// - The approval requests of a Pi session gated by run hooks (`piToolHooks.ts`) are no dialogs: never listed here;
//   claude-bare, whose approvals are all run hooks' (`claudeToolHooks.ts`), declares no `dialogs`
// - Declares its capabilities in `CAPABILITIES` and, per bare harness, those not proven in
//   `UNPROVEN_CAPABILITIES_BY_HARNESS`; `engine.ts` assembles the engine's and each harness's set from them
// Works with `engine.ts` (delegates here), `events.ts` (`dialog.requested`, `dialog.ended`) and `wire.ts`.
import {
  EngineError,
  type Capability,
  type DialogAnswer,
  type DialogRequest,
  type EngineEvent,
  type HarnessId,
  type SessionId,
} from "harness-bridge";

import { translatingWireErrors, unsupported } from "./errors";
import { isPiToolApprovalItem } from "./piToolHooks";
import type { T3TurnItem } from "./transcriptItems";
import type { HarnessCapabilities, UnprovenCapabilitiesByHarness } from "./turnControl";
import type { Wire } from "./wire";
import type { T3Thread } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["dialogs"]);
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {
  "claude-bare": ["dialogs"],
  "codex-bare": ["dialogs"],
};

/** The label the fork gives the one option of Pi's single-line input (`piQuestion`). */
const SINGLE_LINE_INPUT_OPTION_LABEL = "Submit empty value";
const OPEN_DIALOG_ITEM_STATUS = "waiting";
const CANCEL_DECISION = "cancel";

/** One record of the projection's `runtimeRequests`, as far as this adapter reads it. */
export type T3RuntimeRequest = {
  id: string;
  status: "pending" | "resolved" | "expired" | "cancelled";
  createdAt: string;
  decision?: string;
};

type T3UserInputQuestion = {
  id: string;
  header: string;
  question: string;
  options: { label: string; value: string }[];
  initialAnswer?: string;
};

/** The turn item that shows a runtime request. */
export type T3DialogItem = T3TurnItem &
  (
    | { type: "approval_request"; requestId: string; prompt: string }
    | { type: "user_input_request"; requestId: string; questions: T3UserInputQuestion[] }
  );

type DialogRecords = { thread: T3Thread; runtimeRequests: T3RuntimeRequest[]; turnItems: T3TurnItem[] };
type DialogOutcome = Extract<EngineEvent, { type: "dialog.ended" }>["outcome"];
export type ForkResponse =
  | { decision: "accept" | "decline" | "cancel" }
  | { decision: "decline"; feedback: string }
  | { answers: Record<string, string> };

export async function pendingDialogs(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
): Promise<DialogRequest[]> {
  const records = await dialogRecordsOf(wire, capabilitiesOf, id);
  const pendingRequests = records.runtimeRequests
    .filter((request) => request.status === "pending")
    .toSorted((first, second) => first.createdAt.localeCompare(second.createdAt));
  // A request whose turn item the fork has not stored yet is not listed until it has.
  return pendingRequests.flatMap((request) => {
    const item = dialogItemOf(records.turnItems, request.id);
    return item === undefined || isPiToolApprovalItem(item) ? [] : [toDialogRequest(item)];
  });
}

export async function answerDialog(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  requestId: string,
  answer: DialogAnswer,
): Promise<void> {
  const { threadId, forkRequestId } = decodeDialogRequestId(requestId);
  const records = await dialogRecordsOf(wire, capabilitiesOf, threadId as SessionId);
  const request = records.runtimeRequests.find((candidate) => candidate.id === forkRequestId);
  const item = dialogItemOf(records.turnItems, forkRequestId);
  if (request?.status !== "pending" || item === undefined) {
    throw new EngineError("not_found", `No open dialog request ${requestId}`);
  }
  await respondToRuntimeRequest(wire, threadId, forkRequestId, forkResponseOf(item, answer));
}

/** Answers the fork's runtime request `forkRequestId` of thread `threadId`. */
export async function respondToRuntimeRequest(
  wire: Wire,
  threadId: string,
  forkRequestId: string,
  response: ForkResponse,
): Promise<void> {
  const command = { type: "runtime-request.respond", commandId: crypto.randomUUID(), threadId, requestId: forkRequestId };
  await translatingWireErrors(wire.call("orchestration.dispatchCommand", { ...command, ...response }));
}

/** Whether the session events of a thread on `harness` carry dialog events. */
export function isDialogHarness(harness: HarnessId): boolean {
  const isUnproven = UNPROVEN_CAPABILITIES_BY_HARNESS[harness]?.includes("dialogs") ?? false;
  return CAPABILITIES.has("dialogs") && !isUnproven;
}

/** Whether a fork turn item shows a runtime request that still waits for its answer. */
export function isOpenDialogItem(item: T3TurnItem): item is T3DialogItem {
  const isDialogItem = item.type === "approval_request" || item.type === "user_input_request";
  return isDialogItem && item.status === OPEN_DIALOG_ITEM_STATUS;
}

/** How an ended runtime request ended; `undefined` while it is pending. */
export function dialogOutcomeOf(request: T3RuntimeRequest): DialogOutcome | undefined {
  if (request.status === "pending") return undefined;
  const isAnswered = request.status === "resolved" && request.decision !== CANCEL_DECISION;
  return isAnswered ? "answered" : "cancelled";
}

export function encodeDialogRequestId(threadId: string, forkRequestId: string): string {
  return JSON.stringify([threadId, forkRequestId]);
}

export function toDialogRequest(item: T3DialogItem): DialogRequest {
  const title = item.title ?? "";
  const base = {
    requestId: encodeDialogRequestId(item.threadId, item.requestId),
    session: item.threadId as SessionId,
    title,
    timeoutMs: null,
  };
  if (item.type === "approval_request") {
    return { ...base, kind: "confirm", message: textBesidesTitle(item.prompt, title) };
  }
  const question = onlyQuestionOf(item);
  const detail = textBesidesTitle(question.question, title);
  if (question.initialAnswer !== undefined) {
    const prefill = question.initialAnswer === "" ? null : question.initialAnswer;
    return { ...base, kind: "input", message: null, placeholder: detail, prefill, multiline: true };
  }
  if (isSingleLineInput(question)) {
    return { ...base, kind: "input", message: null, placeholder: detail, prefill: null, multiline: false };
  }
  return { ...base, kind: "select", message: detail, options: question.options.map((option) => option.value) };
}

/** The thread's runtime requests and turn items; rejects as an operation on the session must. */
async function dialogRecordsOf(wire: Wire, capabilitiesOf: HarnessCapabilities, id: SessionId): Promise<DialogRecords> {
  const records = await translatingWireErrors(
    wire.call<DialogRecords>("orchestration.getThreadProjection", {
      threadId: id,
      fields: ["runtimeRequests", "turnItems"],
    }),
  );
  if (!capabilitiesOf(records.thread.providerInstanceId as HarnessId).has("dialogs")) throw unsupported("dialogs");
  return records;
}

function dialogItemOf(turnItems: T3TurnItem[], forkRequestId: string): T3DialogItem | undefined {
  return turnItems.find(
    (item): item is T3DialogItem =>
      (item.type === "approval_request" || item.type === "user_input_request") &&
      (item as T3DialogItem).requestId === forkRequestId,
  );
}

function forkResponseOf(item: T3DialogItem, answer: DialogAnswer): ForkResponse {
  if ("cancelled" in answer && answer.cancelled === true) return { decision: "cancel" };
  const dialog = toDialogRequest(item);
  if (item.type === "approval_request") {
    if (!("confirmed" in answer)) throw wrongAnswer(dialog, "{ confirmed: boolean }");
    return { decision: answer.confirmed ? "accept" : "decline" };
  }
  if (!("value" in answer) || typeof answer.value !== "string") throw wrongAnswer(dialog, "{ value: string }");
  if (dialog.kind === "select" && !dialog.options.includes(answer.value)) {
    throw wrongAnswer(dialog, `a value of ${JSON.stringify(dialog.options)}`);
  }
  return { answers: { [onlyQuestionOf(item).id]: answer.value } };
}

function wrongAnswer(dialog: DialogRequest, expected: string): EngineError {
  return new EngineError("invalid_input", `Dialog ${dialog.requestId} (${dialog.kind}) takes ${expected} or { cancelled: true }`);
}

function decodeDialogRequestId(requestId: string): { threadId: string; forkRequestId: string } {
  let decoded: unknown;
  try {
    decoded = JSON.parse(requestId);
  } catch {
    decoded = undefined;
  }
  const isRequestId = Array.isArray(decoded) && decoded.length === 2 && decoded.every((part) => typeof part === "string");
  if (!isRequestId) throw new EngineError("not_found", `Unknown dialog request ${requestId}`);
  const [threadId, forkRequestId] = decoded as [string, string];
  return { threadId, forkRequestId };
}

function onlyQuestionOf(item: Extract<T3DialogItem, { type: "user_input_request" }>): T3UserInputQuestion {
  const [question] = item.questions;
  if (question === undefined || item.questions.length !== 1) {
    throw new EngineError("unavailable", `The fork's dialog item ${item.id} holds ${item.questions.length} questions, expected one`);
  }
  return question;
}

function isSingleLineInput(question: T3UserInputQuestion): boolean {
  const [onlyOption] = question.options;
  return question.options.length === 1 && onlyOption?.value === "" && onlyOption.label === SINGLE_LINE_INPUT_OPTION_LABEL;
}

/** The fork shows the title as the question when Pi sent no further text. */
function textBesidesTitle(text: string, title: string): string | null {
  return text.trim() === "" || text === title ? null : text;
}
