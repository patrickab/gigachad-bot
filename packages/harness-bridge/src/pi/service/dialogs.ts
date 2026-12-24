// Operation group of Pi's extension UI: the dialogs an extension asks as `DialogRequest`s and their answers
// (capability `dialogs`), and the status lines and notices it emits as `status` / `notice` items (`statusItems`).
// - Pi asks and shows these over `extension_ui_request` events (contract `pi-facts`), observed on every live session
//   (`LiveSession.observe`). None of them is an entry of the session file: everything here lives in the service's
//   memory, so a service restart forgets open dialogs, status lines and notices
// - Dialogs: Pi's `select`, `confirm`, `input` and `editor` (an `input` with `multiline`), announced as
//   `dialog.requested`; `requestId` = JSON `[session, Pi's request id]`. Answered with Pi's `extension_ui_response`
//   (Pi sends no response record). Each ends with exactly one `dialog.ended`: `answered` / `cancelled` by
//   `answerDialog`; `cancelled` when the turn that asked it ended (Pi is told so, in case it still waits) or its Pi
//   process ended; `timed_out` once Pi's `timeout` (ms) passed, as Pi then resolves the dialog itself
// - The tool hook extension's approval request of a gated session is no dialog: `toolHooks.ts` takes it
// - Status lines: one item per key, id `status:<key>`, origin harness; a key's first line is `item.added`, every change
//   `item.updated` of the same item (`text: null` clears it); `turn` and `at` stay those of the first line. When the
//   Pi process that set a line ends, its lines are cleared the same way (its extensions are gone; a new process sets
//   its own), so a session whose process closed shows no status item until a new process sets one. A cleared key
//   keeps its item, so setting it again updates the same id
// - Notices: Pi's `notify`, one `notice` item each, kept for the service's life
// - Transcript (`Sessions.addTranscriptItems`): after the conversation's items, the notices in order, then the status
//   lines set now (cleared ones left out)
// - `turn` of an item: the turn running when it arrived, else the empty key (a line set between turns names no turn)
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `DIALOG_METHODS`. Works with `sessions.ts`
// (live sessions, turn ends, transcript) and `liveSession.ts` (Pi events, `send`, `onExit`).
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
import type { LiveSession } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import { isToolApprovalRequest } from "./toolHooks";
import { isSteerOpening } from "./turnControl";

/** The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`. */
export const DIALOG_METHODS = {
  pendingDialogs: "dialogs.pending",
  answerDialog: "dialogs.answer",
} as const;

/** The turn key of an item that arrived while no turn ran. */
const NO_TURN_KEY = "";
const NOTICE_LEVELS = ["info", "warning", "error"] as const;

type StatusItem = Extract<TranscriptItem, { type: "status" }>;
type NoticeItem = Extract<TranscriptItem, { type: "notice" }>;
type DialogOutcome = Extract<EngineEvent, { type: "dialog.ended" }>["outcome"];
type PiDialogResponse = { value: string } | { confirmed: boolean } | { cancelled: true };

type OpenDialog = {
  request: DialogRequest;
  piRequestId: string;
  live: LiveSession;
  /** The turn running when Pi asked it; `null` for one asked between turns. */
  turnKey: string | null;
  timeout: ReturnType<typeof setTimeout> | undefined;
};

/** A key's status item and the Pi process that set its line last; `null` once cleared, so no ended one is kept. */
type StatusLine = { item: StatusItem; setBy: LiveSession | null };

const dialogs: OperationGroup = {
  capabilities: ["dialogs", "statusItems"],
  methods: Object.values(DIALOG_METHODS),
  register: ({ service, sessions }) => {
    const extensionUi = new ExtensionUi(service, sessions);
    service.registerMethod(DIALOG_METHODS.pendingDialogs, (input: { id: SessionId }) =>
      extensionUi.pendingDialogs(input.id),
    );
    service.registerMethod(DIALOG_METHODS.answerDialog, (input: { requestId: string; answer: DialogAnswer }) =>
      extensionUi.answerDialog(input.requestId, input.answer),
    );
  },
};

export default dialogs;

class ExtensionUi {
  /** By `requestId`, in the order Pi asked them. */
  private readonly openDialogs = new Map<string, OpenDialog>();
  private readonly statusLinesBySession = new Map<SessionId, Map<string, StatusLine>>();
  private readonly noticesBySession = new Map<SessionId, NoticeItem[]>();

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
    sessions.addTranscriptItems((id) => this.transcriptItemsOf(id));
    sessions.onSessionDeleted((id) => {
      this.statusLinesBySession.delete(id);
      this.noticesBySession.delete(id);
    });
  }

  async pendingDialogs(id: SessionId): Promise<DialogRequest[]> {
    await this.sessions.getSession(id);
    return [...this.openDialogs.values()].flatMap((open) => (open.request.session === id ? [open.request] : []));
  }

  answerDialog(requestId: string, answer: DialogAnswer): void {
    const open = this.openDialogs.get(requestId);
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
        return this.setStatusLine(live, String(event.statusKey), textOrNull(event.statusText));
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
    this.openDialogs.set(request.requestId, open);
    this.appendEvent(live.id, { type: "dialog.requested", request });
  }

  private endDialog(open: OpenDialog, outcome: DialogOutcome): void {
    if (this.openDialogs.get(open.request.requestId) !== open) return;
    this.openDialogs.delete(open.request.requestId);
    clearTimeout(open.timeout);
    this.appendEvent(open.request.session, { type: "dialog.ended", requestId: open.request.requestId, outcome });
  }

  /** Called as a turn of `id` stops running: the dialogs its turn asked no longer have an asker. */
  private cancelDialogsOfEndedTurns(id: SessionId): void {
    const runningKey = this.sessions.runningTurnOf(id)?.key;
    for (const open of [...this.openDialogs.values()]) {
      const isOfEndedTurn = open.request.session === id && open.turnKey !== null && open.turnKey !== runningKey;
      if (!isOfEndedTurn) continue;
      this.endDialog(open, "cancelled");
      open.live.send({ type: "extension_ui_response", id: open.piRequestId, cancelled: true });
    }
  }

  private processEnded(live: LiveSession): void {
    for (const open of [...this.openDialogs.values()]) {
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
    const item: NoticeItem = {
      id: `notice:${crypto.randomUUID()}`,
      turn: turnOf(live),
      at: new Date().toISOString(),
      type: "notice",
      origin: { kind: "harness" },
      level,
      text: String(event.message ?? ""),
    };
    const notices = this.noticesBySession.get(live.id) ?? [];
    notices.push(item);
    this.noticesBySession.set(live.id, notices);
    this.appendEvent(live.id, { type: "item.added", item });
  }

  private transcriptItemsOf(id: SessionId): TranscriptItem[] {
    const notices = this.noticesBySession.get(id) ?? [];
    const statusItems = [...(this.statusLinesBySession.get(id)?.values() ?? [])].map((line) => line.item);
    return [...notices, ...statusItems.filter((item) => item.text !== null)];
  }

  private appendEvent(
    session: SessionId,
    event:
      | { type: "dialog.requested"; request: DialogRequest }
      | { type: "dialog.ended"; requestId: string; outcome: DialogOutcome }
      | { type: "item.added" | "item.updated"; item: TranscriptItem },
  ): void {
    this.api.appendEvent({ ...event, session, at: new Date().toISOString() });
  }
}

function turnOf(live: LiveSession): TurnId {
  return encodeTurnId(live.id, live.activeTurnKey ?? NO_TURN_KEY);
}

/** The contract's request for Pi's dialog `event`, one of `select`, `confirm`, `input`, `editor`. */
function dialogRequestOf(session: SessionId, requestId: string, event: PiRecord): DialogRequest {
  const timeoutMs = typeof event.timeout === "number" ? event.timeout : null;
  const base = { requestId, session, title: String(event.title ?? ""), timeoutMs };
  switch (event.method) {
    case "select": {
      const options = Array.isArray(event.options) ? event.options.map(String) : [];
      return { ...base, kind: "select", message: null, options };
    }
    case "confirm":
      return { ...base, kind: "confirm", message: textOrNull(event.message) };
    case "editor":
      return { ...base, kind: "input", message: null, placeholder: null, prefill: textOrNull(event.prefill), multiline: true };
    default:
      return { ...base, kind: "input", message: null, placeholder: textOrNull(event.placeholder), prefill: null, multiline: false };
  }
}

/** What Pi gets for `answer`; rejects `invalid_input` for an answer that does not fit the dialog's kind. */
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

/** A non-empty string as it is; anything else (absent, empty) as `null`. */
function textOrNull(value: unknown): string | null {
  return typeof value === "string" && value !== "" ? value : null;
}
