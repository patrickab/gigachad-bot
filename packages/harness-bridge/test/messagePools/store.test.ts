import { Database } from "bun:sqlite";
import { afterEach, beforeEach, expect, test } from "bun:test";
import { randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { SessionId } from "../../src/contract";
import {
  type MessageDraft,
  type MessageStore,
  openMessageStore,
  QuestionClosedError,
  UnknownMessageError,
} from "../../src/messagePools/store";
import type { MessageId } from "../../src/messagePools/types";

const STORE_MODULE = join(import.meta.dir, "../../src/messagePools/store.ts");
const ASKER = "asker" as SessionId;
const WORKER = "worker" as SessionId;

let directory: string;
let statePath: string;
let openStores: MessageStore[];
let holders: Bun.Subprocess[];

beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "message-store-"));
  statePath = join(directory, "pools", "messages.sqlite");
  openStores = [];
  holders = [];
});

afterEach(async () => {
  for (const store of openStores) store.close();
  for (const holder of holders) {
    holder.kill("SIGKILL");
    await holder.exited;
  }
  await rm(directory, { recursive: true, force: true });
});

async function open(): Promise<MessageStore> {
  const store = await openMessageStore(statePath);
  openStores.push(store);
  return store;
}

function message(text: string, to: SessionId = WORKER): MessageDraft {
  return { kind: "message", pool: "crew", from: ASKER, to, text };
}

const question: MessageDraft = { kind: "question", pool: "crew", from: ASKER, to: WORKER, text: "which?", default: null };

function answerTo(id: string): MessageDraft {
  return { kind: "answer", pool: "crew", from: WORKER, to: ASKER, text: "this", question: id as never };
}

/** Another process that opens the store, appends `text`, reports the id and stays alive. */
async function startHolder(text: string): Promise<{ process: Bun.Subprocess; id: string }> {
  const script = `
    const { openMessageStore } = await import(${JSON.stringify(STORE_MODULE)});
    const store = await openMessageStore(${JSON.stringify(statePath)});
    console.log(store.append(${JSON.stringify(message(text))}).message.id);
    setInterval(() => {}, 1000);
  `;
  const holder = Bun.spawn([process.execPath, "-e", script], { stdout: "pipe", stderr: "inherit" });
  holders.push(holder);
  const { value } = await holder.stdout.getReader().read();
  return { process: holder, id: new TextDecoder().decode(value).trim() };
}

test("a second open store is refused until the first closes", async () => {
  const first = await open();

  await expect(openMessageStore(statePath)).rejects.toThrow(statePath);
  first.close();
  await open();
});

test("a killed holder blocks nobody and what it appended survives", async () => {
  const holder = await startHolder("kept");
  await expect(openMessageStore(statePath)).rejects.toThrow("another open store");

  holder.process.kill("SIGKILL");
  await holder.process.exited;
  const successor = await open();

  expect(successor.find(holder.id)?.text).toBe("kept");
});

test("each inbox keeps the order of append across a restart", async () => {
  const before = await open();
  for (const text of ["first", "second", "third"]) before.append(message(text));
  before.append(message("elsewhere", ASKER));
  before.close();

  const after = await open();

  expect(after.undelivered(WORKER).map((stored) => stored.text)).toEqual(["first", "second", "third"]);
  expect(after.addressesWithUndelivered().sort()).toEqual([ASKER, WORKER]);
});

test.each([
  ["no database", async () => writeFile(statePath, "not a database, but long enough to be read as a header".repeat(4))],
  ["a newer format", async () => new Database(statePath).run("PRAGMA user_version = 2")],
  ["another program's database", async () => new Database(statePath).run("CREATE TABLE other (value)")],
])("a file holding %s is refused and stays as it was", async (_case, damage) => {
  (await open()).close();
  await rm(statePath);
  await damage();
  const before = await readFile(statePath);

  await expect(openMessageStore(statePath)).rejects.toThrow(statePath);
  expect(await readFile(statePath)).toEqual(before);
});

test("a message with an id the store holds, an answer included, changes nothing and is answered as not new", async () => {
  const store = await open();
  const { message: asked } = store.append(question);
  const answer = { ...answerTo(asked.id), id: randomUUID() as string as MessageId };
  const first = store.append(answer);
  expect(first).toMatchObject({ isNew: true, message: answer });

  expect(store.append(answer)).toEqual({ message: first.message, isNew: false });
  expect(store.append({ ...message("other"), id: answer.id })).toEqual({ message: first.message, isNew: false });

  expect(store.undelivered(ASKER)).toEqual([first.message]);
  expect(store.undelivered(WORKER)).toEqual([asked]);
});

test("an answer closes its question once", async () => {
  const store = await open();
  const { message: asked } = store.append(question);
  store.markDelivered(WORKER, [asked.id]);
  expect(store.openQuestions(WORKER)).toEqual([asked as never]);

  store.append(answerTo(asked.id));

  expect(store.openQuestions(WORKER)).toEqual([]);
  expect(() => store.append(answerTo(asked.id))).toThrow(QuestionClosedError);
  expect(store.undelivered(ASKER)).toHaveLength(1);
});

test("markDelivered with a foreign id records nothing", async () => {
  const store = await open();
  const { message: own } = store.append(message("own"));
  const { message: foreign } = store.append(message("foreign", ASKER));

  expect(() => store.markDelivered(WORKER, [own.id, foreign.id])).toThrow(UnknownMessageError);

  expect(store.undelivered(WORKER)).toEqual([own]);
});

test("a message goes back once", async () => {
  const store = await open();
  const { message: asked } = store.append(question);

  const returned = store.returnToSender(asked.id, null);

  expect(returned).toMatchObject({ kind: "returned", from: WORKER, to: ASKER, text: "which?", original: asked.id });
  expect(store.returnToSender(asked.id, null)).toBeUndefined();
  expect(store.undelivered(WORKER)).toEqual([]);
  expect(store.undelivered(ASKER)).toEqual([returned!]);
  expect(store.openQuestions(WORKER)).toEqual([]);
  expect(() => store.markDelivered(WORKER, [asked.id])).toThrow(UnknownMessageError);
});

test("prune keeps undelivered and unreacted messages", async () => {
  const store = await open();
  const { message: undelivered } = store.append(message("undelivered"));
  const { message: unreacted } = store.append(message("unreacted", ASKER));
  const { message: settled } = store.append(message("settled", ASKER));
  store.markReacted(undelivered.id);
  store.markReacted(settled.id);
  store.markDelivered(ASKER, [unreacted.id, settled.id]);

  store.prune(new Date(Date.now() + 1000));

  expect(store.find(settled.id)).toBeUndefined();
  expect(store.find(undelivered.id)).toEqual(undelivered);
  expect(store.withoutReaction()).toEqual([unreacted]);
});
