// A change to a session that Pi records as entries in the session file, made through whoever may write the file:
<<<<<<< 5d7bc8a99f28c26c76e38294031d73f296765722
// - With a running Pi process Pi itself makes and records it (`throughPi`), since Pi is then the file's writer
// - Outside a turn that is a write like any other: under the writer lock (refused `open_elsewhere`, recorded as the
//   service's own), and a process behind the file is restarted first, else its entry would hang on an old leaf and
//   drop the other writer's turns. A turn running in Pi holds that lock itself, so a change then goes straight to Pi;
//   while a turn is still on its way to Pi, the change waits for the lock and so for that turn's end
// - Without a process the entries are appended under the writer lock (so the `open_elsewhere` check applies), chained by
=======
// - With a running Pi process, also while a turn runs, Pi itself makes and records it (`throughPi`)
// - While a turn starts its Pi process, the change waits for that process, not for the writer lock: the turn holds the
//   lock until it ended
// - Without one the entries are appended under the writer lock (so the `open_elsewhere` check applies), chained by
>>>>>>> 36ac8e868a69f244b157ddd42a21b1e81d59798d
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
  /** Has to send Pi a request: a process started for the change is past its start-up writes only once it answered one. */
  throughPi(live: LiveSession): Promise<void>;
  /** The entries Pi would append, without `id`, `parentId` and `timestamp`. */
  entries: readonly ({ type: string } & Record<string, unknown>)[];
};

export async function applyRecordedChange(
  { service, sessions }: { service: ServiceApi; sessions: Sessions },
  session: CatalogueEntry,
  change: RecordedChange,
): Promise<SessionSummary> {
<<<<<<< 5d7bc8a99f28c26c76e38294031d73f296765722
  const live = sessions.liveSessionOf(session.id);
  if (live === undefined) {
    await service.withSessionWriter(session, () => applyWithoutKnownProcess(sessions, session, change));
  } else if (live.activeTurnKey !== null) {
=======
  const live = sessions.liveSessionOf(session.id) ?? (await sessions.liveSessionOfRunningTurn(session.id));
  if (live !== undefined) {
>>>>>>> 36ac8e868a69f244b157ddd42a21b1e81d59798d
    await change.throughPi(live);
  } else {
    await sessions.writeThroughPi(session.id, (holdingFile) => change.throughPi(holdingFile));
  }
  return sessions.announceSession(session.id);
}

/**
 * Appends the change to the session file, or applies it through a Pi process started while this waited for the lock.
 * Call it holding the writer lock: `Sessions.writeThroughPi` would wait for that lock forever.
 */
async function applyWithoutKnownProcess(sessions: Sessions, session: CatalogueEntry, change: RecordedChange): Promise<void> {
  const hasStartedMeanwhile = sessions.liveSessionOf(session.id) !== undefined;
  if (!hasStartedMeanwhile) return appendToSessionFile(sessions, session, change.entries);
  await change.throughPi(await sessions.liveSessionHoldingFile(session.id));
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
