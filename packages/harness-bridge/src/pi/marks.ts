// The marks a user puts on a session (archived, pinned, visibility), kept in `<stateDir>/marks.json`. A session without
// a stored mark reads as unmarked.
import { join } from "node:path";

import type { SessionId, SessionVisibility } from "../contract";
import { readFileUnlessMissing, writeFileByRename } from "../files";

export type SessionMarks = { archived: boolean; pinned: boolean; visibility: SessionVisibility };

type StoredMarks = Map<SessionId, SessionMarks>;

const MARKS_FILE = "marks.json";
const UNMARKED: SessionMarks = { archived: false, pinned: false, visibility: "listed" };

const lastWriteByStateDir = new Map<string, Promise<void>>();

/** Reads the marks once; the returned lookup answers for every session. */
export async function readMarks(stateDir: string): Promise<(session: SessionId) => SessionMarks> {
  const stored = await readStoredMarks(stateDir);
  return (session) => stored.get(session) ?? UNMARKED;
}

export function markSession(stateDir: string, session: SessionId, marks: Partial<SessionMarks>): Promise<void> {
  return updateStoredMarks(stateDir, (stored) => {
    const updated = { ...(stored.get(session) ?? UNMARKED), ...marks };
    const isMarked = updated.archived || updated.pinned || updated.visibility === "hidden";
    if (isMarked) stored.set(session, updated);
    else stored.delete(session);
  });
}

export function forgetMarks(stateDir: string, session: SessionId): Promise<void> {
  return updateStoredMarks(stateDir, (stored) => {
    stored.delete(session);
  });
}

/**
 * Stores the `visibility` of a session before its file is written. The mark stays if that write fails, so that a file
 * left half written does not show as listed.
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
  const previousWrite = lastWriteByStateDir.get(stateDir) ?? Promise.resolve();
  const thisWrite = previousWrite.then(write);
  // A failed write rejects to its caller only; the next one still runs.
  lastWriteByStateDir.set(stateDir, thisWrite.catch(() => undefined));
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
