// Changes of a session that Pi records as entries of its file, like a new name or model: made by the session's Pi, or
// appended to the file while none runs.
import { appendFile, stat } from "node:fs/promises";

import type { SessionSummary } from "harness-bridge";

import type { CatalogueEntry } from "../catalogue";
import type { PiEntry } from "../sessionFile";
import type { LiveSession } from "./liveSession";
import type { ServiceApi } from "./server";
import type { SessionFileCache } from "./sessionFiles";
import type { Sessions } from "./sessions";

const ENTRY_ID_LENGTH = 8;

export type RecordedChange = {
  /** Makes the change in the running Pi, which records it itself. */
  throughPi(live: LiveSession): Promise<void>;
  /** The entries Pi would append, without `id`, `parentId` and `timestamp`. */
  entries: readonly ({ type: string } & Record<string, unknown>)[];
};

/** Applies `change` without waiting for a running turn to end, then announces the session; answers its summary. */
export async function applyRecordedChange(
  { service, sessions }: { service: ServiceApi; sessions: Sessions },
  session: CatalogueEntry,
  change: RecordedChange,
): Promise<SessionSummary> {
  const liveInTurn = await sessions.liveSessionOfRunningTurn(session.id);
  if (liveInTurn !== undefined) {
    await change.throughPi(liveInTurn);
  } else {
    await service.withSessionWriter(session, () => {
      const isPiRunning = sessions.liveSessionOf(session.id) !== undefined;
      if (isPiRunning) return sessions.writeThroughPiHoldingLock(session.id, (live) => change.throughPi(live));
      return appendToSessionFile(sessions.sessionFiles, session.file, change.entries);
    });
  }
  return sessions.announceSession(session.id);
}

/** Appends `payloads` to the session file as Pi would. */
export async function appendToSessionFile(
  sessionFiles: SessionFileCache,
  file: string,
  payloads: RecordedChange["entries"],
): Promise<void> {
  const { entries, wholeLineBytes } = await sessionFiles.read(file);
  const { size } = await stat(file);
  const usedEntryIds = new Set(entries.map((entry) => entry.id));
  let parentId = entries.at(-1)?.id ?? null;
  const lines: string[] = [];
  for (const { type, ...fields } of payloads) {
    const id = unusedEntryId(usedEntryIds);
    lines.push(`${JSON.stringify({ type, id, parentId, timestamp: new Date().toISOString(), ...fields })}\n`);
    parentId = id;
  }
  // A killed Pi may have left its last line unfinished.
  const lineBreak = size > wholeLineBytes ? "\n" : "";
  await appendFile(file, lineBreak + lines.join(""));
}

/** An id for a session file's entry, of the length Pi's own ids have. */
export function newEntryId(): string {
  return crypto.randomUUID().replaceAll("-", "").slice(0, ENTRY_ID_LENGTH);
}

/** Answers a new entry id and adds it to `usedEntryIds`. */
function unusedEntryId(usedEntryIds: Set<string>): string {
  let id: string;
  do id = newEntryId();
  while (usedEntryIds.has(id));
  usedEntryIds.add(id);
  return id;
}
