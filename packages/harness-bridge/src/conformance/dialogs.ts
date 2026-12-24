// Conformance suite: extension dialogs. A dialog the harness asks arrives as `dialog.requested`, is listed by
// `pendingDialogs` until it ends, reaches the harness when answered (also from another connection) or cancelled, and
// ends with exactly one `dialog.ended`, also when its turn is interrupted; both events arrive in the session scope and
// in scope `{ all: true }`, and replay exactly on a resume of either.
// Wrong answers reject: an unknown or ended request `not_found`, an answer not fitting the kind `invalid_input`.
// Runs only when the subject's harness declares `dialogs`; the dialogs are played by the subject's `askDialog`
// scenario, whose turn completes with the answer as the harness received it. Never asserts `timeoutMs`: an engine may
// carry the harness's timeout or not. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type {
  AgentDefinition,
  DialogAnswer,
  DialogRequest,
  Engine,
  EngineEvent,
  SessionId,
  SessionSummary,
  TurnId,
} from "harness-bridge";

import {
  readEvents,
  rejectionOf,
  useEngine,
  useHarnessCapabilities,
  type ConformanceScenarios,
  type ConformanceSubject,
  type EventReader,
} from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const CANCELLED_ANSWER_TEXT = "cancelled";
const UNKNOWN_REQUEST_ID = "unknown-dialog-request";

type AskedDialog = Parameters<NonNullable<ConformanceScenarios["askDialog"]>>[0];
type DialogEvent = Extract<EngineEvent, { type: "dialog.requested" | "dialog.ended" }>;
type DialogEnded = Extract<EngineEvent, { type: "dialog.ended" }>;

const SELECT: AskedDialog = { kind: "select", title: "Pick a colour", options: ["red", "green", "blue"] };
const CONFIRM: AskedDialog = { kind: "confirm", title: "Delete the draft?", message: "The draft cannot be restored" };
const INPUT: AskedDialog = { kind: "input", title: "Your name", multiline: false };
const MULTILINE_INPUT: AskedDialog = { kind: "input", title: "Release notes", multiline: true, prefill: "draft notes" };

/** Each kind answered: the request as it must arrive, the answer, and the text the harness then received. */
const ANSWERED_CASES: { dialog: AskedDialog; request: Partial<DialogRequest>; answer: DialogAnswer; received: string }[] = [
  {
    dialog: SELECT,
    request: { kind: "select", title: "Pick a colour", options: ["red", "green", "blue"] },
    answer: { value: "green" },
    received: "green",
  },
  {
    dialog: CONFIRM,
    request: { kind: "confirm", title: "Delete the draft?", message: "The draft cannot be restored" },
    answer: { confirmed: false },
    received: "false",
  },
  {
    dialog: INPUT,
    request: { kind: "input", title: "Your name", multiline: false, prefill: null },
    answer: { value: "Ada" },
    received: "Ada",
  },
  {
    dialog: MULTILINE_INPUT,
    request: { kind: "input", title: "Release notes", multiline: true, prefill: "draft notes" },
    answer: { value: "line one\nline two" },
    received: "line one\nline two",
  },
];

/** Answers that do not fit the dialog's kind. */
const UNFITTING_ANSWERS: { dialog: AskedDialog; answer: DialogAnswer }[] = [
  { dialog: SELECT, answer: { value: "purple" } },
  { dialog: SELECT, answer: { confirmed: true } },
  { dialog: CONFIRM, answer: { value: "yes" } },
  { dialog: INPUT, answer: { confirmed: true } },
];

function isDialogEvent(event: EngineEvent): event is DialogEvent {
  return event.type === "dialog.requested" || event.type === "dialog.ended";
}

function isEndOf(requestId: string): (event: EngineEvent) => event is DialogEnded {
  return (event): event is DialogEnded => event.type === "dialog.ended" && event.requestId === requestId;
}

function isTurnEnd(turn: TurnId): (event: EngineEvent) => boolean {
  return (event) => event.type === "turn.ended" && event.turn === turn;
}

export function registerDialogSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: extension dialogs`, () => {
    const engine = useEngine(subject);
    const answeringEngine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isDialogsDeclared = () => harnessCapabilities().has("dialogs");

    /** A fresh session asked `dialog`, with its events read from before the turn and the request as it arrived. */
    const openDialog = async (dialog: AskedDialog) => {
      const created = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });
      const session = created.id;
      const events = readEvents(engine().events({ session }));
      const text = askDialogScenario(subject)(dialog);
      const turn = await engine().send(session, { message: [{ type: "text", text }] });
      const requested = await events.until((event) => event.type === "dialog.requested");
      const { request } = requested as Extract<EngineEvent, { type: "dialog.requested" }>;
      return { session, turn, events, request };
    };

    test(
      "each kind arrives requested and pending, reaches the harness when answered and ends once",
      async () => {
        if (!isDialogsDeclared()) return;
        for (const { dialog, request: expectedRequest, answer, received } of ANSWERED_CASES) {
          const { session, turn, events, request } = await openDialog(dialog);
          try {
            expect(request).toMatchObject({ ...expectedRequest, session });
            expect(await engine().pendingDialogs(session)).toEqual([request]);

            await answeringEngine().answerDialog(request.requestId, answer);
            expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
            expect(await assistantTextOf(engine(), session, turn)).toBe(received);
            await events.until(isTurnEnd(turn));
            expect(events.seen.filter((event) => event.type === "dialog.requested")).toHaveLength(1);
            const ended = events.seen.filter(isEndOf(request.requestId));
            expect(ended.map((event) => event.outcome)).toEqual(["answered"]);
            expect(await engine().pendingDialogs(session)).toEqual([]);
          } finally {
            await events.close();
          }
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a cancelled dialog reaches the harness as cancelled and ends once, cancelled",
      async () => {
        if (!isDialogsDeclared()) return;
        const { session, turn, events, request } = await openDialog(CONFIRM);
        try {
          await engine().answerDialog(request.requestId, { cancelled: true });
          expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
          expect(await assistantTextOf(engine(), session, turn)).toBe(CANCELLED_ANSWER_TEXT);
          await events.until(isTurnEnd(turn));
          const ended = events.seen.filter(isEndOf(request.requestId));
          expect(ended.map((event) => event.outcome)).toEqual(["cancelled"]);
          expect(await engine().pendingDialogs(session)).toEqual([]);
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "interrupting the turn ends its open dialog once, cancelled",
      async () => {
        if (!isDialogsDeclared()) return;
        const { session, turn, events, request } = await openDialog(SELECT);
        try {
          await engine().interrupt(session);
          expect(await engine().awaitTurn(turn)).toEqual({ status: "interrupted" });
          await events.until(isEndOf(request.requestId));
          await events.until(isTurnEnd(turn));
          const ended = events.seen.filter(isEndOf(request.requestId));
          expect(ended.map((event) => event.outcome)).toEqual(["cancelled"]);
          expect(await engine().pendingDialogs(session)).toEqual([]);
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "dialog events replay exactly on a resume from before the request",
      async () => {
        if (!isDialogsDeclared()) return;
        const { turn, events, request, session } = await openDialog(SELECT);
        try {
          await engine().answerDialog(request.requestId, { value: "red" });
          await events.until(isTurnEnd(turn));
          const requestedIndex = events.seen.findIndex((event) => event.type === "dialog.requested");
          const before = events.seen[requestedIndex - 1];
          if (before === undefined) throw new Error("No event came before dialog.requested to resume from");

          const resumed = readEvents(answeringEngine().events({ session }, before.cursor));
          try {
            await resumed.until(isEndOf(request.requestId));
            const original = events.seen.filter(isDialogEvent);
            expect(resumed.seen.filter(isDialogEvent)).toEqual(original);
          } finally {
            await resumed.close();
          }
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "the all scope yields a session's dialog.requested and its one dialog.ended, and replays both from an earlier cursor",
      async () => {
        if (!isDialogsDeclared()) return;
        const allEvents = readEvents(engine().events({ all: true }));
        try {
          const { session, events, request } = await openDialog(SELECT);
          await events.close();
          await answeringEngine().answerDialog(request.requestId, { value: "red" });
          const lastEvent = await untilIdleAgain(allEvents, session);

          const dialogEvents = allEvents.seen.filter(isDialogEvent).filter((event) => event.session === session);
          expect(dialogEvents).toMatchObject([
            { type: "dialog.requested", request },
            { type: "dialog.ended", requestId: request.requestId, outcome: "answered" },
          ]);

          const requestedIndex = allEvents.seen.findIndex((event) => event.cursor === dialogEvents[0]?.cursor);
          const before = allEvents.seen[requestedIndex - 1];
          if (before === undefined) throw new Error("No { all: true } event came before dialog.requested to resume from");
          const resumed = readEvents(answeringEngine().events({ all: true }, before.cursor));
          try {
            await resumed.until((event) => event.cursor === lastEvent.cursor);
            expect(resumed.seen).toEqual(allEvents.seen.slice(requestedIndex));
          } finally {
            await resumed.close();
          }
        } finally {
          await allEvents.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "an unknown or ended request rejects not_found",
      async () => {
        if (!isDialogsDeclared()) return;
        const unknownError = await rejectionOf(engine().answerDialog(UNKNOWN_REQUEST_ID, { cancelled: true }));
        expect(unknownError).toMatchObject({ code: "not_found" });

        const { turn, events, request } = await openDialog(SELECT);
        try {
          await engine().answerDialog(request.requestId, { value: "blue" });
          expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
          const endedError = await rejectionOf(engine().answerDialog(request.requestId, { value: "red" }));
          expect(endedError).toMatchObject({ code: "not_found" });
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "an answer not fitting the dialog's kind rejects invalid_input and leaves it open",
      async () => {
        if (!isDialogsDeclared()) return;
        for (const { dialog, answer } of UNFITTING_ANSWERS) {
          const { session, turn, events, request } = await openDialog(dialog);
          try {
            const error = await rejectionOf(engine().answerDialog(request.requestId, answer));
            expect(error).toMatchObject({ code: "invalid_input" });
            expect(await engine().pendingDialogs(session)).toEqual([request]);
            await engine().answerDialog(request.requestId, { cancelled: true });
            expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
          } finally {
            await events.close();
          }
        }
      },
      TURN_TIMEOUT_MS,
    );
  });
}

/** The all-scope event announcing that `session` ran a turn and is idle again; `allEvents` must not be read yet. */
function untilIdleAgain(allEvents: EventReader, session: SessionId): Promise<EngineEvent> {
  const announces = (event: EngineEvent, status: SessionSummary["status"]) =>
    event.type === "session.updated" && event.session === session && event.summary.status === status;
  return allEvents.until(
    (event) => announces(event, "idle") && allEvents.seen.some((earlier) => announces(earlier, "running")),
  );
}

/** The subject's dialog scenario; a harness that declares `dialogs` must provide it. */
function askDialogScenario(subject: ConformanceSubject): NonNullable<ConformanceScenarios["askDialog"]> {
  if (subject.scenarios.askDialog === undefined) {
    throw new Error(`${subject.name}: the harness declares dialogs, so scenarios.askDialog is required`);
  }
  return subject.scenarios.askDialog;
}

async function assistantTextOf(engine: Engine, session: SessionId, turn: TurnId): Promise<string> {
  const { items } = await engine.transcript(session);
  return items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : [])).join("");
}
