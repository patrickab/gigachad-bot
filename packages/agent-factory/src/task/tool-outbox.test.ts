import { afterEach, expect, test } from "bun:test";
import { appendFileSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Engine } from "harness-bridge";
import type { PoolMessage } from "harness-bridge/message-pools";
import { openQuestions, pendingMessages, pointClientAt } from "../agents/message-client.ts";
import { type MessageHost, openMessageHost } from "../agents/message-host.ts";
import { messageData, type PoolKind, poolName, postAddress } from "../agents/messages.ts";
import type { NoteData } from "../answers.ts";
import { completeLines, inboxLineText, writeInboxOffset } from "./session-inbox.ts";
import { appendOutbox, drainOutbox, olderMessage, type OutboxLine, takeOverMessage, takeOverOutbox } from "./tool-outbox.ts";

const roots: string[] = [];
let host: MessageHost | undefined;
afterEach(async () => {
  pointClientAt(null);
  await host?.close();
  host = undefined;
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

function newSession() {
  const root = mkdtempSync(join(tmpdir(), "factory-outbox-"));
  roots.push(root);
  return { dir: join(root, "sessions"), id: "session-1" };
}

const note = (text: string): OutboxLine => ({ kind: "note", note: { kind: "risk", text } });
const ask: OutboxLine = { kind: "ask", question: "Which way?", ask: null };

test("a drain answers the lines appended since the last one, oldest first and each once", async () => {
  const session = newSession();
  expect(await drainOutbox(session)).toEqual([]);
  await appendOutbox(session, note("first"));
  await appendOutbox(session, ask);
  expect(await drainOutbox(session)).toEqual([note("first"), ask]);
  expect(await drainOutbox(session)).toEqual([]);
  await appendOutbox(session, note("later"));
  expect(await drainOutbox(session)).toEqual([note("later")]);
  expect(await drainOutbox(session)).toEqual([]);
});

const TASK_ID = "task-1";
const pool = poolName({ kind: "coder", task: TASK_ID });
const SEAT = { pool, post: postAddress({ role: "coder", task: TASK_ID }), partner: postAddress({ role: "supervisor", pool }) };

/** Opens the pools in this process, with a coder's pool nobody ever leaves. */
async function openPools(root: string): Promise<void> {
  const kind: PoolKind = { name: "coder", seatsOf: async () => [], members: async () => [], standing: async () => ({ state: "member" }) };
  host = await openMessageHost({ kinds: [kind], engine: {} as Engine, stateDir: root });
  pointClientAt(host);
}

const waitingFor = async (post: typeof SEAT.post): Promise<PoolMessage[]> => (await pendingMessages(post)).map(({ message }) => message);

/** What a runner that died right after its takeover leaves: the messages posted, the offset not moved. */
const forgetDrain = (session: { dir: string; id: string }) => writeInboxOffset(join(session.dir, `${session.id}.outbox.jsonl`), 0);

test("the old tools' ask and notes reach the partner once although the takeover is repeated; a left note stays the task's", async () => {
  const session = newSession();
  await openPools(roots.at(-1)!);
  const ruling = { question: "Which way?", problem: "p", implications: "i", options: [{ label: "left", implications: "l", recommended: true }, { label: "right", implications: "r" }] };
  await appendOutbox(session, { kind: "ask", question: "WHICH-WAY", ask: ruling as never });
  await appendOutbox(session, { kind: "note", note: { kind: "contract_change", text: "CHANGE" } });
  await appendOutbox(session, note("RISK"));
  await appendOutbox(session, { kind: "note", note: { kind: "left", text: "LEFT", point: "p1" } });

  const left: NoteData[] = [];
  await takeOverOutbox(session, TASK_ID, SEAT, (kept) => left.push(kept));
  await forgetDrain(session);
  await takeOverOutbox(session, TASK_ID, SEAT, () => {});

  const [question, ...notes] = await waitingFor(SEAT.partner);
  expect(question).toMatchObject({ kind: "question", from: SEAT.post, text: "WHICH-WAY", default: null });
  expect(messageData(question!).ask?.options.map(({ label }) => label)).toEqual(["left", "right"]);
  expect(notes).toEqual([
    expect.objectContaining({ kind: "message", text: expect.stringContaining("CHANGE") }),
    expect.objectContaining({ kind: "message", text: expect.stringContaining("RISK") }),
  ]);
  expect(left).toEqual([{ kind: "left", text: "LEFT", point: "p1" }]);
});

test("inbox lines with a sender line reach the coder once although the takeover is repeated, the first as the answer to the question the task waits on", async () => {
  const session = newSession();
  const root = roots.at(-1)!;
  await openPools(root);
  await appendOutbox(session, ask);
  await takeOverOutbox(session, TASK_ID, SEAT, () => {});
  const [question] = await openQuestions(SEAT.partner);

  const inbox = join(root, "task.inbox");
  const texts = ["From the supervisor:\nTHIS-WAY\nplease", "From your orchestrator:\nUSE-TABS", "/factory cancel", "a contract changed"];
  appendFileSync(inbox, texts.map((text) => `${JSON.stringify({ text })}\n`).join(""));
  const lines = (await completeLines(inbox, 0)).map(({ line, start }) => ({ start, older: olderMessage(inboxLineText(line)!) }));
  expect(lines.map(({ older }) => older?.text)).toEqual(["THIS-WAY\nplease", "USE-TABS", undefined, undefined]);

  const waiting = { state: "waiting_answer" as const, questionMessage: question!.id };
  const running = { state: "running" as const };
  for (const snapshot of [waiting, waiting]) await takeOverMessage({ ...lines[0]!.older!, offset: lines[0]!.start }, TASK_ID, SEAT, snapshot);
  for (const snapshot of [running, running]) await takeOverMessage({ ...lines[1]!.older!, offset: lines[1]!.start }, TASK_ID, SEAT, snapshot);

  const received = await waitingFor(SEAT.post);
  expect(received).toEqual([
    expect.objectContaining({ kind: "answer", question: question!.id, from: SEAT.partner, text: "THIS-WAY\nplease", data: { author: "supervisor" } }),
    expect.objectContaining({ kind: "message", from: SEAT.partner, text: "USE-TABS" }),
  ]);
  expect(received[1]).not.toHaveProperty("data");
});
