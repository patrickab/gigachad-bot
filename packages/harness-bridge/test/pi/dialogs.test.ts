// Extension dialogs and status items of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and
// state dirs: a dialog is announced and listed, its answer reaches the extension and the turn goes on, wrong answers
// reject, a dialog whose Pi process ends is no longer listed, and status lines show as one item per key, live and in
// the transcript, also once the Pi process that set them ended. No process is left after the service stops.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import {
  EngineError,
  type AgentDefinition,
  type DialogAnswer,
  type DialogRequest,
  type Engine,
  type EngineEvent,
  type HarnessId,
  type ModelId,
  type SessionId,
  type TranscriptItem,
  type TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import {
  askDialog,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  reply,
  setStatusLine,
  type FakePiDialog,
} from "../support/fakePi";
import { startQuietService } from "../support/quietService";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
const COLOURS: FakePiDialog = { kind: "select", title: "Pick a colour", options: ["red", "green", "blue"] };
const CONFIRM: FakePiDialog = { kind: "confirm", title: "Delete the draft?", message: "It cannot be restored" };

let root: string;
let engine: Engine;
let stateDir: string;
let workspace: string;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-dialogs-"));
  const agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  await startQuietService({ agentDir, stateDir });
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

async function newSession(): Promise<SessionId> {
  return (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
}

function send(session: SessionId, text: string): Promise<TurnId> {
  return engine.send(session, { message: [{ type: "text", text }] });
}

/** A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. */
function readEvents(session: SessionId) {
  const iterator = engine.events({ session })[Symbol.asyncIterator]();
  const seen: EngineEvent[] = [];
  return {
    seen,
    async until(isWanted: (event: EngineEvent) => boolean): Promise<EngineEvent> {
      const earlier = seen.find(isWanted);
      if (earlier !== undefined) return earlier;
      while (true) {
        const step = await iterator.next();
        if (step.done) throw new Error(`The events ended early: ${JSON.stringify(seen)}`);
        seen.push(step.value);
        if (isWanted(step.value)) return step.value;
      }
    },
    close: async () => void (await iterator.return?.()),
  };
}

/** A fresh session whose turn asks `dialog`, with its events and the request as announced. */
async function openDialog(dialog: FakePiDialog) {
  const session = await newSession();
  const events = readEvents(session);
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

function isTurnEnd(turn: TurnId): (event: EngineEvent) => boolean {
  return (event) => event.type === "turn.ended" && event.turn === turn;
}

function endsOf(events: EngineEvent[], request: DialogRequest): string[] {
  return events.flatMap((event) =>
    event.type === "dialog.ended" && event.requestId === request.requestId ? [event.outcome] : [],
  );
}

async function assistantTextOf(session: SessionId, turn: TurnId): Promise<string> {
  const { items } = await engine.transcript(session);
  return items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : [])).join("");
}

async function rejectionOf(operation: Promise<unknown>): Promise<EngineError> {
  const error = await operation.then(
    () => new Error("Expected a rejection"),
    (rejection: unknown) => rejection,
  );
  expect(error).toBeInstanceOf(EngineError);
  return error as EngineError;
}

test(
  "a dialog is announced and listed, its answer reaches the extension and the turn goes on",
  async () => {
    const { session, turn, events, request } = await openDialog(COLOURS);
    try {
      expect(request).toMatchObject({ session, kind: "select", title: "Pick a colour", options: ["red", "green", "blue"] });
      expect(await engine.pendingDialogs(session)).toEqual([request]);

      await engine.answerDialog(request.requestId, { value: "green" });
      expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
      expect(await assistantTextOf(session, turn)).toBe("green");
      await events.until(isTurnEnd(turn));
      expect(endsOf(events.seen, request)).toEqual(["answered"]);
      expect(await engine.pendingDialogs(session)).toEqual([]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "an answer to an unknown or answered dialog rejects not_found, one not fitting its kind invalid_input",
  async () => {
    expect(await rejectionOf(engine.answerDialog("unknown-dialog", { cancelled: true }))).toMatchObject({
      code: "not_found",
    });

    const unfitting: { dialog: FakePiDialog; answer: DialogAnswer }[] = [
      { dialog: COLOURS, answer: { value: "purple" } },
      { dialog: CONFIRM, answer: { value: "yes" } },
    ];
    for (const { dialog, answer } of unfitting) {
      const { session, turn, events, request } = await openDialog(dialog);
      try {
        expect(await rejectionOf(engine.answerDialog(request.requestId, answer))).toMatchObject({ code: "invalid_input" });
        expect(await engine.pendingDialogs(session)).toEqual([request]);

        await engine.answerDialog(request.requestId, { cancelled: true });
        expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
        expect(await assistantTextOf(session, turn)).toBe("cancelled");
        await events.until(isTurnEnd(turn));
        expect(endsOf(events.seen, request)).toEqual(["cancelled"]);
        expect(await rejectionOf(engine.answerDialog(request.requestId, { cancelled: true }))).toMatchObject({
          code: "not_found",
        });
      } finally {
        await events.close();
      }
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
      expect(await engine.awaitTurn(turn)).toMatchObject({ status: "failed" });
      expect(await engine.pendingDialogs(session)).toEqual([]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a status line set and changed shows as one status item per key, live and in the transcript",
  async () => {
    const session = await newSession();
    const events = readEvents(session);
    try {
      for (const [key, text] of [
        ["build", "1 running"],
        ["build", "2 running"],
        ["lint", "checking"],
      ] as const) {
        const turn = await send(session, fakePiPrompt(setStatusLine(key, text), reply("done")));
        expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
      }
      await events.until((event) => isStatusEvent(event) && event.item.text === "checking");

      const statusEvents = events.seen.filter(isStatusEvent);
      const [buildSet, buildChanged, lintSet] = statusEvents;
      expect(statusEvents.map((event) => event.type)).toEqual(["item.added", "item.updated", "item.added"]);
      expect(buildSet!.item).toMatchObject({ type: "status", key: "build", text: "1 running", origin: { kind: "harness" } });
      expect(buildChanged!.item).toEqual({ ...buildSet!.item, text: "2 running" });
      expect(lintSet!.item.id).not.toBe(buildSet!.item.id);

      const stored = (await engine.transcript(session)).items.filter((item) => item.type === "status");
      expect(stored).toEqual([buildChanged!.item, lintSet!.item]);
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
    const events = readEvents(session);
    const setBuildLine = async (text: string) => {
      const turn = await send(session, fakePiPrompt(setStatusLine("build", text), reply("done")));
      expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
    };
    try {
      await setBuildLine("1 running");
      await execFileAsync("pkill", ["-KILL", "-f", session]);
      await events.until((event) => isStatusEvent(event) && event.item.text === null);
      const { items } = await engine.transcript(session);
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

test("after stopService no process of the test is left", async () => {
  await stopService(stateDir);
  const { stdout } = await execFileAsync("pgrep", ["-f", root]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  expect(stdout.split("\n").filter((line) => line !== "")).toEqual([]);
});
