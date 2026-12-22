// Operation group of `archive` and `pin` (capabilities `archive`, `pin`): setting and clearing a session's marks.
// - Refuses an unknown session `not_found`; then stores the mark (`../marks.ts`, in `stateDir`) and announces the
//   session (`session.updated` with its summary as marked)
// - Takes no writer lock: marks never touch the session file, so a running turn or a terminal Pi holding the session
//   neither delays nor refuses them
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `MARK_METHODS`.
import type { SessionId } from "harness-bridge";

import { markSession } from "../marks";
import type { OperationGroup } from "./sessionMethods";

/** The service methods of the `Engine` operations of the same name. */
export const MARK_METHODS = {
  archive: "sessions.archive",
  pin: "sessions.pin",
} as const;

export type ArchiveInput = { id: SessionId; archived: boolean };

export type PinInput = { id: SessionId; pinned: boolean };

const marks: OperationGroup = {
  capabilities: ["archive", "pin"],
  methods: [MARK_METHODS.archive, MARK_METHODS.pin],
  register: ({ service, sessions }) => {
    const markAndAnnounce = async (id: SessionId, change: { archived: boolean } | { pinned: boolean }) => {
      const entry = await sessions.sessionOnDisk(id);
      await markSession(service.stateDir, id, change);
      await sessions.announce(entry);
    };
    service.registerMethod(MARK_METHODS.archive, ({ id, archived }: ArchiveInput) => markAndAnnounce(id, { archived }));
    service.registerMethod(MARK_METHODS.pin, ({ id, pinned }: PinInput) => markAndAnnounce(id, { pinned }));
  },
};

export default marks;
