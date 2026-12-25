// Extension dialogs, status items and notices of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and
// state dirs, when the session's Pi process ends: its open dialog ends cancelled and is no longer listed, its status
// lines are cleared and set again as the same items, its notices stand before the service's crash notice. The rest is covered by the conformance suites.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type {
  AgentDefinition,
  DialogRequest,
  Engine,
  EngineEvent,
  HarnessId,
  ModelId,
  SessionId,
  TranscriptItem,
  TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import {
  askDialog,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  notify,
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
function readEvents(session: SessionId, client: Engine = engine) {
  const iterator = client.events({ session })[Symbol.asyncIterator]();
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

function endsOf(events: EngineEvent[], request: DialogRequest): string[] {
  return events.flatMap((event) =>
    event.type === "dialog.ended" && event.requestId === request.requestId ? [event.outcome] : [],
  );
}

test(
  "a client subscribing without a cursor gets the open dialog and can answer it, and no longer gets it once ended",
  async () => {
    const { session, turn, events, request } = await openDialog(CONFIRM);
    const laterClient = await connectPi({ agentDir: join(root, "agent"), stateDir, piCommand: fakePiNativeCommand() });
    try {
      const whileOpen = readEvents(session, laterClient);
      const replayed = await whileOpen.until((event) => event.type === "dialog.requested");
      expect(replayed).toMatchObject({ request });
      await laterClient.answerDialog(request.requestId, { confirmed: true });
      expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
      await whileOpen.close();

      const afterEnd = readEvents(session, laterClient);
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
      expect(await engine.awaitTurn(turn)).toMatchObject({ status: "failed" });
      expect(await engine.pendingDialogs(session)).toEqual([]);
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
    const events = readEvents(session);
    try {
      const turn = await send(session, fakePiPrompt(notify("info", "Draft saved"), askDialog(CONFIRM)));
      await events.until((event) => event.type === "dialog.requested");
      await execFileAsync("pkill", ["-KILL", "-f", session]);
      expect(await engine.awaitTurn(turn)).toMatchObject({ status: "failed" });

      const { items } = await engine.transcript(session);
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
