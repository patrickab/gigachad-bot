// Tests of an extension's dialogs, notices and status lines on the fake Pi: who gets them and what a Pi process's end does.
import { expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { promisify } from "node:util";

import type { DialogRequest, EngineEvent, SessionId, TranscriptItem, TurnId } from "harness-bridge";

import { EMPTY_AGENT, readEvents } from "../../src/conformance/subject";
import { askDialog, fakePiPrompt, notify, reply, setStatusLine, type FakePiDialog } from "../support/fakePi";
import { connectFakePi, createFakeSession, sendText } from "../support/piSessions";
import { usePi } from "../support/quietService";

const execFileAsync = promisify(execFile);
const TURN_TIMEOUT_MS = 30_000;
const CONFIRM: FakePiDialog = { kind: "confirm", title: "Delete the draft?", message: "It cannot be restored" };

const home = usePi();

async function newSession(): Promise<SessionId> {
  return createFakeSession(home.engine, { agent: EMPTY_AGENT, workspace: home.workspace });
}

function send(session: SessionId, text: string): Promise<TurnId> {
  return sendText(home.engine, session, text);
}

async function openDialog(dialog: FakePiDialog) {
  const session = await newSession();
  const events = readEvents(home.engine.events({ session }));
  const turn = await send(session, fakePiPrompt(askDialog(dialog)));
  const requested = (await events.until((event) => event.type === "dialog.requested")) as Extract<
    EngineEvent,
    { type: "dialog.requested" }
  >;
  return { session, turn, events, request: requested.request };
}

type StatusEvent = Extract<EngineEvent, { type: "item.added" | "item.updated" }> & {
  item: Extract<TranscriptItem, { type: "status" }>;
};

function isStatusEvent(event: EngineEvent): event is StatusEvent {
  const isItemEvent = event.type === "item.added" || event.type === "item.updated";
  return isItemEvent && event.item.type === "status";
}

function endsOf(events: EngineEvent[], request: DialogRequest): string[] {
  return events.flatMap((event) =>
    event.type === "dialog.ended" && event.requestId === request.requestId ? [event.outcome] : [],
  );
}

test(
  "a client subscribing without a cursor gets the open dialog and can answer it, and no longer gets it once ended",
  async () => {
    const { session, turn, events, request } = await openDialog(CONFIRM);
    const laterClient = await connectFakePi(home);
    try {
      const whileOpen = readEvents(laterClient.events({ session }));
      const replayed = await whileOpen.until((event) => event.type === "dialog.requested");
      expect(replayed).toMatchObject({ request });
      await laterClient.answerDialog(request.requestId, { confirmed: true });
      expect(await home.engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
      await whileOpen.close();

      const afterEnd = readEvents(laterClient.events({ session }));
      await send(session, fakePiPrompt(reply("done")));
      await afterEnd.until((event) => event.type === "turn.ended");
      expect(afterEnd.seen.filter((event) => event.type === "dialog.requested")).toEqual([]);
      await afterEnd.close();
    } finally {
      await events.close();
      await laterClient.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a dialog whose Pi process ends is no longer listed and ends cancelled",
  async () => {
    const { session, turn, events, request } = await openDialog(CONFIRM);
    try {
      await execFileAsync("pkill", ["-KILL", "-f", session]);
      await events.until((event) => event.type === "dialog.ended");
      expect(endsOf(events.seen, request)).toEqual(["cancelled"]);
      expect(await home.engine.awaitTurn(turn)).toMatchObject({ status: "failed" });
      expect(await home.engine.pendingDialogs(session)).toEqual([]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "an extension's notice raised before a notice of the service comes before it in a freshly read transcript",
  async () => {
    const session = await newSession();
    const events = readEvents(home.engine.events({ session }));
    try {
      const turn = await send(session, fakePiPrompt(notify("info", "Draft saved"), askDialog(CONFIRM)));
      await events.until((event) => event.type === "dialog.requested");
      await execFileAsync("pkill", ["-KILL", "-f", session]);
      expect(await home.engine.awaitTurn(turn)).toMatchObject({ status: "failed" });

      const { items } = await home.engine.transcript(session);
      const notices = items.filter((item) => item.type === "notice");
      expect(notices).toMatchObject([{ level: "info", text: "Draft saved" }, { level: "error" }]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a status line is cleared when its Pi process ends, and set again by the next process it is the same item",
  async () => {
    const session = await newSession();
    const events = readEvents(home.engine.events({ session }));
    const setBuildLine = async (text: string) => {
      const turn = await send(session, fakePiPrompt(setStatusLine("build", text), reply("done")));
      expect(await home.engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
    };
    try {
      await setBuildLine("1 running");
      await execFileAsync("pkill", ["-KILL", "-f", session]);
      await events.until((event) => isStatusEvent(event) && event.item.text === null);
      const { items } = await home.engine.transcript(session);
      expect(items.filter((item) => item.type === "status")).toEqual([]);

      await setBuildLine("2 running");
      await events.until((event) => isStatusEvent(event) && event.item.text === "2 running");
      const [set, cleared, setAgain] = events.seen.filter(isStatusEvent);
      expect(cleared).toMatchObject({ type: "item.updated", item: { ...set!.item, text: null } });
      expect(setAgain).toMatchObject({ type: "item.updated", item: { ...set!.item, text: "2 running" } });
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);
