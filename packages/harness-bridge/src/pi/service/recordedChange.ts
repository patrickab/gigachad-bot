// A change to a session that Pi records as entries in the session file, made through whoever may write the file:
// - With a running Pi process, also while a turn runs, Pi itself makes and records it (`throughPi`)
// - While a turn starts its Pi process, the change waits for that process, not for the writer lock: the turn holds the
//   lock until it ended
// - Without one the entries are appended under the writer lock (so the `open_elsewhere` check applies), chained by
//   `parentId` as Pi appends them; the next process reads them from the file. No process is started
// - The catalogue learns of it on its next read: `announceSession` refreshes the grown file and announces
//   `session.updated`
// Used by the operation groups `modelSwitch.ts` and `rename.ts`.
import { appendFile } from "node:fs/promises";

import type { SessionSummary } from "harness-bridge";

import type { CatalogueEntry } from "../catalogue";
import type { LiveSession } from "./liveSession";
import type { ServiceApi } from "./server";
import type { Sessions } from "./sessions";

const ENTRY_ID_LENGTH = 8;

export type RecordedChange = {
  throughPi(live: LiveSession): Promise<void>;
  /** The entries Pi would append, without `id`, `parentId` and `timestamp`. */
  entries: readonly ({ type: string } & Record<string, unknown>)[];
};

export async function applyRecordedChange(
  { service, sessions }: { service: ServiceApi; sessions: Sessions },
  session: CatalogueEntry,
  change: RecordedChange,
): Promise<SessionSummary> {
  const live = sessions.liveSessionOf(session.id) ?? (await sessions.liveSessionOfRunningTurn(session.id));
  if (live !== undefined) {
    await change.throughPi(live);
  } else {
    await service.withSessionWriter(session, async () => {
      const startedMeanwhile = sessions.liveSessionOf(session.id);
      if (startedMeanwhile !== undefined) return change.throughPi(startedMeanwhile);
      await appendToSessionFile(sessions, session, change.entries);
    });
  }
  return sessions.announceSession(session.id);
}

async function appendToSessionFile(sessions: Sessions, session: CatalogueEntry, payloads: RecordedChange["entries"]): Promise<void> {
  const { entries } = await sessions.sessionFiles.read(session.file);
  const usedEntryIds = new Set(entries.map((entry) => entry.id));
  let parentId = entries.at(-1)?.id ?? null;
  const lines: string[] = [];
  for (const { type, ...fields } of payloads) {
    const id = unusedEntryId(usedEntryIds);
    lines.push(`${JSON.stringify({ type, id, parentId, timestamp: new Date().toISOString(), ...fields })}\n`);
    parentId = id;
  }
  await appendFile(session.file, lines.join(""));
}

/** A fresh 8-hex entry id not in `usedEntryIds`, added to it. */
function unusedEntryId(usedEntryIds: Set<string>): string {
  let id: string;
  do id = crypto.randomUUID().replaceAll("-", "").slice(0, ENTRY_ID_LENGTH);
  while (usedEntryIds.has(id));
  usedEntryIds.add(id);
  return id;
}
