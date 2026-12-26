// The message store of the message pools: one SQLite file with one inbox per address, in the order stored.
// - Every write is one transaction and durable when its call returns, a power loss included
// - The file stays locked while the store is open (exclusive locking mode), so one store per file exists across all
//   processes; the operating system frees the lock when its holder dies
// - A file that cannot be read as a store of this format is refused and left as it is
// Consumes: the types of `types.ts`. The tool and the delivery of this folder build on it.
import type { Database } from "bun:sqlite";
import { randomUUID } from "node:crypto";
import { mkdir } from "node:fs/promises";
import { dirname } from "node:path";
import { EngineError } from "../contract";
import type { Address, DistributiveOmit, MessageId, PoolMessage } from "./types";

const STORE_FORMAT = 1;

// `sequence`: the order of `append`. `outcome`: how the message left its inbox, null while undelivered.
const SCHEMA = `
  CREATE TABLE messages (
    sequence INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    recipient TEXT NOT NULL,
    message TEXT NOT NULL,
    outcome TEXT CHECK (outcome IN ('delivered', 'returned', 'dropped')),
    settled_at TEXT,
    is_open_question INTEGER NOT NULL,
    has_reaction INTEGER NOT NULL DEFAULT 0
  );
  CREATE INDEX inboxes ON messages (recipient, sequence) WHERE outcome IS NULL;
  PRAGMA user_version = ${STORE_FORMAT};
`;

/** `PoolMessage` without `at`, kept as a union over `kind`; without an `id` the store gives one. */
export type MessageDraft = DistributiveOmit<PoolMessage, "id" | "at"> & { id?: MessageId };
export type Question = Extract<PoolMessage, { kind: "question" }>;

export class QuestionClosedError extends EngineError {
  constructor(question: string) {
    super("conflict", `question ${question} is not open`);
  }
}

export class UnknownMessageError extends Error {
  constructor(id: string, address: Address) {
    super(`${address} has no message ${id}`);
  }
}

/** The message is in the store, so sending it again would give it twice. */
export class StoredMessageError extends EngineError {
  constructor(problem: string) {
    super("unavailable", problem);
  }
}

export interface MessageStore {
  /** Stores a new message at the end of its recipient's inbox; its `id` must be new to the store. An `answer` closes its question in the same step; throws `QuestionClosedError` when that is not open. */
  append(draft: MessageDraft): PoolMessage;
  /** Any stored message, delivered or not. */
  find(id: string): PoolMessage | undefined;
  /** Oldest first, across all pools. */
  undelivered(address: Address): PoolMessage[];
  addressesWithUndelivered(): Address[];
  /** Questions to `address` that have no answer and did not go back, oldest first; delivered or not. */
  openQuestions(address: Address): Question[];
  /** Records them as delivered; one that already is stays so. Throws `UnknownMessageError` and records nothing when one is not of `address` or went back. */
  markDelivered(address: Address, ids: readonly string[]): void;
  /** In one step: the undelivered message `id` leaves its inbox and a `returned` one is stored for its sender. `undefined` when it is no longer undelivered. */
  returnToSender(id: string, inCharge: Address | null): PoolMessage | undefined;
  /** The undelivered message `id` leaves its inbox without going anywhere. */
  drop(id: string): void;
  /** Messages whose reaction (`onStored`) has not resolved yet, in the order stored. */
  withoutReaction(): PoolMessage[];
  markReacted(id: string): void;
  /** Deletes messages that were delivered, went back or were dropped before `before` and whose reaction resolved. */
  prune(before: Date): void;
  /** Idempotent. */
  close(): void;
}

/** Rejects when the file cannot be read, has a newer format, or another open store holds it. Creates the directory. */
export async function openMessageStore(statePath: string): Promise<MessageStore> {
  await mkdir(dirname(statePath), { recursive: true });
  return messageStore(await openLockedDatabase(statePath));
}

async function openLockedDatabase(statePath: string): Promise<Database> {
  // Loaded here, as the package entry must stay loadable by programs that do not run on Bun.
  const { Database } = await import("bun:sqlite");
  let database: Database | undefined;
  try {
    database = new Database(statePath);
    database.run("PRAGMA locking_mode = EXCLUSIVE");
    database.run("PRAGMA synchronous = EXTRA");
    database.transaction(prepareSchema).exclusive(database);
    return database;
  } catch (error) {
    database?.close();
    const isHeld = (error as { code?: string }).code === "SQLITE_BUSY";
    const problem = isHeld ? "another open store holds it" : (error as Error).message;
    throw new EngineError("unavailable", `The message store ${statePath} cannot be opened: ${problem}`);
  }
}

/** Creates the tables in an empty file; throws for a file that is no intact store of this format. */
function prepareSchema(database: Database): void {
  const { user_version: format } = database.query("PRAGMA user_version").get() as { user_version: number };
  const isEmptyFile = format === 0 && database.query("SELECT 1 FROM sqlite_schema").get() === null;
  if (isEmptyFile) {
    database.run(SCHEMA);
    return;
  }
  if (format !== STORE_FORMAT) throw new Error(`it has format ${format}, expected ${STORE_FORMAT}`);

  const { quick_check: damage } = database.query("PRAGMA quick_check").get() as { quick_check: string };
  if (damage !== "ok") throw new Error(`it is damaged: ${damage}`);
}

type MessageRow = { message: string };

function messageStore(database: Database): MessageStore {
  function messagesWhere(condition: string, ...values: string[]): PoolMessage[] {
    const rows = database
      .query<MessageRow, string[]>(`SELECT message FROM messages WHERE ${condition} ORDER BY sequence`)
      .all(...values);
    return rows.map((row) => JSON.parse(row.message) as PoolMessage);
  }

  function find(id: string): PoolMessage | undefined {
    return messagesWhere("id = ?", id)[0];
  }

  function insert(draft: MessageDraft): PoolMessage {
    const id = draft.id ?? (randomUUID() as string as MessageId);
    const message: PoolMessage = { ...draft, id, at: new Date().toISOString() };
    database.run("INSERT INTO messages (id, recipient, message, is_open_question) VALUES (?, ?, ?, ?)", [
      id,
      message.to,
      JSON.stringify(message),
      message.kind === "question",
    ]);
    return message;
  }

  function closeQuestion(question: string): void {
    const { changes } = database.run(
      "UPDATE messages SET is_open_question = 0 WHERE id = ? AND is_open_question",
      [question],
    );
    if (changes === 0) throw new QuestionClosedError(question);
  }

  /** Whether the message was still undelivered and now left its inbox as `outcome`. */
  function isTakenFromInbox(id: string, outcome: "returned" | "dropped"): boolean {
    const { changes } = database.run(
      "UPDATE messages SET outcome = ?, settled_at = ?, is_open_question = 0 WHERE id = ? AND outcome IS NULL",
      [outcome, new Date().toISOString(), id],
    );
    return changes > 0;
  }

  const append = database.transaction((draft: MessageDraft) => {
    if (draft.kind === "answer") closeQuestion(draft.question);
    return insert(draft);
  });

  const markDelivered = database.transaction((address: Address, ids: readonly string[]) => {
    const deliveredAt = new Date().toISOString();
    for (const id of ids) {
      const { changes } = database.run(
        `UPDATE messages SET outcome = 'delivered', settled_at = coalesce(settled_at, ?)
         WHERE id = ? AND recipient = ? AND (outcome IS NULL OR outcome = 'delivered')`,
        [deliveredAt, id, address],
      );
      if (changes === 0) throw new UnknownMessageError(id, address);
    }
  });

  const returnToSender = database.transaction((id: string, inCharge: Address | null) => {
    if (!isTakenFromInbox(id, "returned")) return undefined;
    const original = find(id)!;
    return insert({
      kind: "returned",
      pool: original.pool,
      from: original.to,
      to: original.from,
      text: original.text,
      data: original.data,
      original: original.id,
      inCharge,
    });
  });

  return {
    append,
    find,
    undelivered: (address) => messagesWhere("recipient = ? AND outcome IS NULL", address),
    addressesWithUndelivered() {
      const rows = database
        .query<{ recipient: Address }, []>("SELECT DISTINCT recipient FROM messages WHERE outcome IS NULL")
        .all();
      return rows.map((row) => row.recipient);
    },
    openQuestions: (address) => messagesWhere("recipient = ? AND is_open_question", address) as Question[],
    markDelivered,
    returnToSender,
    drop(id) {
      isTakenFromInbox(id, "dropped");
    },
    withoutReaction: () => messagesWhere("NOT has_reaction"),
    markReacted(id) {
      database.run("UPDATE messages SET has_reaction = 1 WHERE id = ?", [id]);
    },
    prune(before) {
      database.run("DELETE FROM messages WHERE settled_at < ? AND has_reaction", [before.toISOString()]);
    },
    close: () => database.close(),
  };
}
