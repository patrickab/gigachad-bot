// Read side of a session's marks: whether it is archived or pinned (contract `pi-engine-internals`, "Marks").
// Marks live in `stateDir`, never in session files. Nothing stores any yet, so every session reads unmarked; the
// write side and the storage come with archive and pin, which keep this signature. The service lays the marks over
// the catalogue's listing.
import type { SessionId } from "../contract";

export type SessionMarks = { archived: boolean; pinned: boolean };

const UNMARKED: SessionMarks = { archived: false, pinned: false };

/** Read the marks stored in `stateDir` once; the answer gives each session's marks, unmarked when none are known. */
export async function readMarks(stateDir: string): Promise<(session: SessionId) => SessionMarks> {
  return () => UNMARKED;
}
