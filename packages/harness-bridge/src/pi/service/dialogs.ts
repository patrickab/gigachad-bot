// Pi's extension UI: the dialogs an extension asks and their answers, and the status lines and notices it emits as
// transcript items. All of it is kept in memory, so a service restart forgets it.
import {
  EngineError,
  type DialogAnswer,
  type DialogRequest,
  type EngineEvent,
  type SessionId,
  type TranscriptItem,
  type TurnId,
} from "harness-bridge";

import { encodeTurnId } from "../ids";
import type { PiRecord } from "../piProcess";
import { DIALOG_METHODS, OPERATIONS } from "../wire/operations";
import type { LiveSession } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import { isToolApprovalRequest } from "./toolHooks";
import { isSteerOpening } from "./turnControl";

const NO_TURN_KEY = "";
const NOTICE_LEVELS = ["info", "warning", "error"] as const;

type StatusItem = Extract<TranscriptItem, { type: "status" }>;
type DialogOutcome = Extract<EngineEvent, { type: "dialog.ended" }>["outcome"];
type PiDialogResponse = { value: string } | { confirmed: boolean } | { cancelled: true };

type OpenDialog = {
  request: DialogRequest;
  piRequestId: string;
  live: LiveSession;
  /** `null` for a dialog asked between turns. */
  turnKey: string | null;
  timeout: ReturnType<typeof setTimeout> | undefined;
};

/** `setBy` is `null` once the line is cleared, so that no ended Pi process is kept. */
type StatusLine = { item: StatusItem; setBy: LiveSession | null };

const dialogs: OperationGroup = {
  ...OPERATIONS.dialogs,
  register: ({ service, sessions }) => {
    const extensionUi = new ExtensionUi(service, sessions);
    service.registerMethod(DIALOG_METHODS.pendingDialogs, (input) => extensionUi.pendingDialogs(input.id));
    service.registerMethod(DIALOG_METHODS.answerDialog, (input) =>
      extensionUi.answerDialog(input.requestId, input.answer),
    );
  },
};

export default dialogs;

class ExtensionUi {
  private readonly openDialogsByRequestId = new Map<string, OpenDialog>();
  private readonly statusLinesBySession = new Map<SessionId, Map<string, StatusLine>>();

  constructor(
    private readonly api: ServiceApi,
    private readonly sessions: Sessions,
  ) {
    sessions.onLiveSessionStarted((live) => {
      live.observe((event) => this.takePiEvent(live, event));
      // In event order: an event still queued at the exit would otherwise set a line or dialog of the ended process.
      live.onExit(() => this.processEnded(live));
    });
    sessions.onTurnEnded((id) => this.cancelDialogsOfEndedTurns(id));
    sessions.addTranscriptItems((id) => this.shownStatusItemsOf(id));
    sessions.onSessionDeleted((id) => {
      this.statusLinesBySession.delete(id);
    });
  }

  async pendingDialogs(id: SessionId): Promise<DialogRequest[]> {
    await this.sessions.getSession(id);
    return [...this.openDialogsByRequestId.values()].flatMap((open) => (open.request.session === id ? [open.request] : []));
  }

  answerDialog(requestId: string, answer: DialogAnswer): void {
    const open = this.openDialogsByRequestId.get(requestId);
    if (open === undefined) throw new EngineError("not_found", `No open dialog request ${requestId}`);
    const response = piResponseOf(open.request, answer);
    this.endDialog(open, "cancelled" in response ? "cancelled" : "answered");
    open.live.send({ type: "extension_ui_response", id: open.piRequestId, ...response });
  }

  private takePiEvent(live: LiveSession, event: PiRecord): void {
    if (event.type !== "extension_ui_request" || isToolApprovalRequest(live, event) || isSteerOpening(event)) return;
    switch (event.method) {
      case "select":
      case "confirm":
      case "input":
      case "editor":
        return this.openDialog(live, event);
      case "setStatus":
        return this.setStatusLine(live, String(event.statusKey), nonEmptyStringOrNull(event.statusText));
      case "notify":
        return this.raiseNotice(live, event);
    }
  }

  private openDialog(live: LiveSession, event: PiRecord): void {
    const piRequestId = String(event.id);
    const request = dialogRequestOf(live.id, JSON.stringify([live.id, piRequestId]), event);
    const open: OpenDialog = { request, piRequestId, live, turnKey: live.activeTurnKey, timeout: undefined };
    if (request.timeoutMs !== null) {
      open.timeout = setTimeout(() => this.endDialog(open, "timed_out"), request.timeoutMs);
      open.timeout.unref();
    }
    this.openDialogsByRequestId.set(request.requestId, open);
    this.appendEvent(live.id, { type: "dialog.requested", request });
  }

  private endDialog(open: OpenDialog, outcome: DialogOutcome): void {
    if (this.openDialogsByRequestId.get(open.request.requestId) !== open) return;
    this.openDialogsByRequestId.delete(open.request.requestId);
    clearTimeout(open.timeout);
    this.appendEvent(open.request.session, { type: "dialog.ended", requestId: open.request.requestId, outcome });
  }

  private cancelDialogsOfEndedTurns(id: SessionId): void {
    const runningKey = this.sessions.runningTurnOf(id)?.key;
    for (const open of [...this.openDialogsByRequestId.values()]) {
      const isOfEndedTurn = open.request.session === id && open.turnKey !== null && open.turnKey !== runningKey;
      if (!isOfEndedTurn) continue;
      this.endDialog(open, "cancelled");
      open.live.send({ type: "extension_ui_response", id: open.piRequestId, cancelled: true });
    }
  }

  private processEnded(live: LiveSession): void {
    for (const open of [...this.openDialogsByRequestId.values()]) {
      if (open.live === live) this.endDialog(open, "cancelled");
    }
    for (const [key, line] of this.statusLinesBySession.get(live.id) ?? []) {
      if (line.setBy === live) this.setStatusLine(live, key, null);
    }
  }

  private setStatusLine(live: LiveSession, key: string, text: string | null): void {
    const lines = this.statusLinesBySession.get(live.id) ?? new Map<string, StatusLine>();
    this.statusLinesBySession.set(live.id, lines);
    const known = lines.get(key);
    if (known === undefined && text === null) return;
    const setBy = text === null ? null : live;
    if (known !== undefined && known.item.text === text) {
      known.setBy = setBy;
      return;
    }
    const firstItem: StatusItem = known?.item ?? {
      id: `status:${key}`,
      turn: turnOf(live),
      at: new Date().toISOString(),
      type: "status",
      origin: { kind: "harness" },
      key,
      text,
    };
    const item = { ...firstItem, text };
    lines.set(key, { item, setBy });
    this.appendEvent(live.id, { type: known === undefined ? "item.added" : "item.updated", item });
  }

  private raiseNotice(live: LiveSession, event: PiRecord): void {
    const level = NOTICE_LEVELS.find((candidate) => candidate === event.notifyType) ?? "info";
    this.sessions.addNotice(live.id, turnOf(live), level, String(event.message ?? ""));
  }

  private shownStatusItemsOf(id: SessionId): StatusItem[] {
    const statusItems = [...(this.statusLinesBySession.get(id)?.values() ?? [])].map((line) => line.item);
    return statusItems.filter((item) => item.text !== null);
  }

  private appendEvent(
    session: SessionId,
    event:
      | { type: "dialog.requested"; request: DialogRequest }
      | { type: "dialog.ended"; requestId: string; outcome: DialogOutcome }
      | { type: "item.added" | "item.updated"; item: StatusItem },
  ): void {
    this.api.appendEvent({ ...event, session, at: new Date().toISOString() });
  }
}

function turnOf(live: LiveSession): TurnId {
  return encodeTurnId(live.id, live.activeTurnKey ?? NO_TURN_KEY);
}

function dialogRequestOf(session: SessionId, requestId: string, event: PiRecord): DialogRequest {
  const timeoutMs = typeof event.timeout === "number" ? event.timeout : null;
  const base = { requestId, session, title: String(event.title ?? ""), timeoutMs };
  switch (event.method) {
    case "select": {
      const options = Array.isArray(event.options) ? event.options.map(String) : [];
      return { ...base, kind: "select", message: null, options };
    }
    case "confirm":
      return { ...base, kind: "confirm", message: nonEmptyStringOrNull(event.message) };
    case "editor":
      return { ...base, kind: "input", message: null, placeholder: null, prefill: nonEmptyStringOrNull(event.prefill), multiline: true };
    default:
      return { ...base, kind: "input", message: null, placeholder: nonEmptyStringOrNull(event.placeholder), prefill: null, multiline: false };
  }
}

function piResponseOf(request: DialogRequest, answer: DialogAnswer): PiDialogResponse {
  if ("cancelled" in answer && answer.cancelled === true) return { cancelled: true };
  if (request.kind === "confirm") {
    if ("confirmed" in answer && typeof answer.confirmed === "boolean") return { confirmed: answer.confirmed };
    throw wrongAnswer(request, "{ confirmed: boolean }");
  }
  if (!("value" in answer) || typeof answer.value !== "string") throw wrongAnswer(request, "{ value: string }");
  if (request.kind === "select" && !request.options.includes(answer.value)) {
    throw wrongAnswer(request, `a value of ${JSON.stringify(request.options)}`);
  }
  return { value: answer.value };
}

function wrongAnswer(request: DialogRequest, expected: string): EngineError {
  return new EngineError(
    "invalid_input",
    `Dialog ${request.requestId} (${request.kind}) takes ${expected} or { cancelled: true }`,
  );
}

function nonEmptyStringOrNull(value: unknown): string | null {
  return typeof value === "string" && value !== "" ? value : null;
}
