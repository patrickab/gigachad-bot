// An interrupt of a Pi that never answers the abort, on the fake Pi's native mode: the service ends the process
// after `ABORT_SETTLE_LIMIT_MS` (shortened by `shortAbortLimitModule.ts`), the turn ends interrupted, and the session
// goes on in a fresh process.
import { afterAll, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { AgentDefinition, EngineEvent, HarnessId, ModelId, SessionId, TurnId } from "harness-bridge";

import { transcriptWhen } from "../../src/conformance/subject";
import { connectService, stopService } from "../../src/pi/client";
import { PiEngine } from "../../src/pi/engine";
import {
  busyUntilAborted,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  reply,
  revealConversation,
  sendCustomMessage,
} from "../support/fakePi";

const TURN_TIMEOUT_MS = 20_000;
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
/** A Pi extension that drops every `abort`: the running turn goes on, and the request stays unanswered. */
const IGNORE_ABORT_EXTENSION = `
export default function ignoreAbort() {
  const receive = fakePiWire.receive;
  fakePiWire.receive = (line) => {
    if (!line.includes('"type":"abort"')) receive(line);
  };
}
`;

const root = await mkdtemp(join(tmpdir(), "pi-stuck-interrupt-"));
const directories = { agentDir: join(root, "agent"), stateDir: join(root, "state") };
const workspace = join(root, "workspace");
const extension = join(root, "ignoreAbort.ts");
await mkdir(directories.agentDir);
await mkdir(workspace);
await writeFile(extension, IGNORE_ABORT_EXTENSION);

const engine = new PiEngine(
  await connectService({
    ...directories,
    piCommand: fakePiNativeCommand(),
    extraModules: [join(import.meta.dir, "shortAbortLimitModule.ts")],
  }),
);

afterAll(async () => {
  await engine.close();
  await stopService(directories.stateDir);
  await rm(root, { recursive: true, force: true });
});

async function send(session: SessionId, text: string): Promise<TurnId> {
  return engine.send(session, { message: [{ type: "text", text }] });
}

/** The events up to the first `session.updated` after the `turn.ended` of `turn`. */
async function eventsThroughEndOf(turn: TurnId, sessionEvents: AsyncIterable<EngineEvent>): Promise<EngineEvent[]> {
  const events: EngineEvent[] = [];
  let hasEnded = false;
  for await (const event of sessionEvents) {
    events.push(event);
    hasEnded ||= event.type === "turn.ended" && event.turn === turn;
    if (hasEnded && event.type === "session.updated") break;
  }
  return events;
}

test(
  "interrupting a turn whose Pi ignores the abort ends it, and the session goes on with its conversation",
  async () => {
    const agent: AgentDefinition = {
      systemPrompt: "",
      tools: [],
      mcpServers: [],
      skills: [],
      contextFiles: [],
      extras: { extensions: [extension] },
    };
    const { id: session } = await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace });
    await engine.awaitTurn(await send(session, fakePiPrompt(reply("remembered answer"))));
    // The custom message ends the assistant message before it, so the transcript shows that the turn runs.
    const note = sendCustomMessage("test.note", "note", { display: false });
    const stuck = await send(session, fakePiPrompt(reply("partial"), note, busyUntilAborted()));
    await transcriptWhen(engine, session, (items) => items.some((item) => item.type === "assistant" && item.turn === stuck));

    const sessionEvents = engine.events({ session });
    await engine.interrupt(session);
    const result = await engine.awaitTurn(stuck);
    const events = await eventsThroughEndOf(stuck, sessionEvents);
    const next = await engine.awaitTurn(await send(session, fakePiPrompt(revealConversation())));

    expect(result).toEqual({ status: "interrupted" });
    const ends = events.filter((event) => event.type === "turn.ended" && event.turn === stuck);
    expect(ends).toEqual([expect.objectContaining({ result: { status: "interrupted" } })]);
    const errorNotices = events.filter(
      (event) => event.type === "item.added" && event.item.type === "notice" && event.item.level === "error",
    );
    expect(errorNotices).toEqual([]);
    expect(next.status).toBe("completed");
    const { items } = await engine.transcript(session);
    expect(JSON.stringify(items.at(-1))).toContain("remembered answer");
    // Read again from the file, by now without the process that ran the stuck turn
    expect(await engine.awaitTurn(stuck)).toEqual({ status: "interrupted" });
  },
  TURN_TIMEOUT_MS,
);
