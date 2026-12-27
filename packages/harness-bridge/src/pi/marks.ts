// A session's marks (archived, pinned, visibility): their storage in `stateDir`, the read side the service lays over the
// catalogue's listing and the write side of `archive`, `pin` and `setVisibility` (contract `pi-engine-internals`, "Marks").
// - Stored in `<stateDir>/marks.json`, one entry per session with at least one mark set, written by rename so a
//   reader sees the old or the new file whole; never in a session file, so a session open in a terminal Pi is marked too
// - Writes are read-modify-write of the one file: they are serialized per `stateDir` inside this process, which holds
//   as long as only the service (one per `stateDir`) writes marks
// - An entry may lack a mark added after it was written: it then reads as unmarked
// - `forgetMarks` drops every mark of a session; deleting a session calls it
// Read and written by the service's sessions (`service/sessions.ts`) and its marks group (`service/marks.ts`).
import { join } from "node:path";

import type { SessionId, SessionVisibility } from "../contract";
import { readFileUnlessMissing, writeFileByRename } from "./files";

export type SessionMarks = { archived: boolean; pinned: boolean; visibility: SessionVisibility };

type StoredMarks = Map<SessionId, SessionMarks>;

const MARKS_FILE = "marks.json";
const UNMARKED: SessionMarks = { archived: false, pinned: false, visibility: "listed" };

/** The last write queued per `stateDir`; each write starts after the one before it settled. */
const queuedWrites = new Map<string, Promise<void>>();

/** Read the marks stored in `stateDir` once; the answer gives each session's marks, unmarked when none are known. */
export async function readMarks(stateDir: string): Promise<(session: SessionId) => SessionMarks> {
  const stored = await readStoredMarks(stateDir);
  return (session) => stored.get(session) ?? UNMARKED;
}

/** Sets the given marks of `session`, keeping the others. */
export function markSession(stateDir: string, session: SessionId, marks: Partial<SessionMarks>): Promise<void> {
  return updateStoredMarks(stateDir, (stored) => {
    const updated = { ...(stored.get(session) ?? UNMARKED), ...marks };
    const isMarked = updated.archived || updated.pinned || updated.visibility === "hidden";
    if (isMarked) stored.set(session, updated);
    else stored.delete(session);
  });
}

/** Drops every mark of `session`, as if it was never marked. */
export function forgetMarks(stateDir: string, session: SessionId): Promise<void> {
  return updateStoredMarks(stateDir, (stored) => {
    stored.delete(session);
  });
}

/**
 * Stores the `visibility` of a session about to be created; call it before its file is written. When that write fails the
 * mark stays: one without a session is harmless, while a file left half written must not show as listed.
 */
export async function markNewSession(stateDir: string, session: SessionId, visibility: SessionVisibility | undefined): Promise<void> {
  if (visibility === "hidden") await markSession(stateDir, session, { visibility });
}

function updateStoredMarks(stateDir: string, update: (stored: StoredMarks) => void): Promise<void> {
  const write = async () => {
    const stored = await readStoredMarks(stateDir);
    update(stored);
    await writeStoredMarks(stateDir, stored);
  };
  const previousWrite = queuedWrites.get(stateDir) ?? Promise.resolve();
  const thisWrite = previousWrite.then(write);
  // A failed write rejects to its caller only; the next one still runs.
  queuedWrites.set(stateDir, thisWrite.catch(() => undefined));
  return thisWrite;
}

async function readStoredMarks(stateDir: string): Promise<StoredMarks> {
  const content = await readFileUnlessMissing(join(stateDir, MARKS_FILE));
  if (content === undefined) return new Map();
  const entries = Object.entries(JSON.parse(content) as Record<string, Partial<SessionMarks>>);
  return new Map(entries.map(([id, marks]) => [id as SessionId, { ...UNMARKED, ...marks }]));
}

async function writeStoredMarks(stateDir: string, stored: StoredMarks): Promise<void> {
  await writeFileByRename(join(stateDir, MARKS_FILE), JSON.stringify(Object.fromEntries(stored)));
}
