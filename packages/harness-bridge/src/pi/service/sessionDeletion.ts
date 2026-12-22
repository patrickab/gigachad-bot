// Operation group of `deleteSession` (capability `delete`): the one operation of the Pi engine that removes a session
// file (contract `pi-engine`, "Session files").
// - Order: the running turn is interrupted (pending messages dropped, `turn.ended` `interrupted`), then under the
//   session's writer lock the session is removed and `session.deleted` appended last, so it follows every other event
//   of the session in both scopes; the event log drops the session's own log with it (`eventLog.ts`)
// - Removed: the session file (told to the catalogue), its setup, launch directory and Pi process, what every group
//   keeps for it in memory (`Sessions.removeSession` and its `onSessionDeleted` listeners), its marks. The workspace
//   and a fork (a file of its own) stay
// - The lock is taken with the session on disk, so a Pi outside the service holding it refuses `conflict` /
//   `open_elsewhere` and the file stays. A second deletion waiting for the lock finds the session gone: `not_found`
// - Trap: the interrupt comes before that refusal, so a turn of the service running while a terminal Pi also holds
//   the file ends interrupted and the session stays
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `SESSION_DELETION_METHODS`.
import type { SessionId } from "harness-bridge";

import { forgetMarks } from "../marks";
import type { OperationGroup } from "./sessionMethods";

/** The service method of the `Engine` operation of the same name. */
export const SESSION_DELETION_METHODS = {
  deleteSession: "sessions.delete",
} as const;

export type DeleteSessionInput = { id: SessionId };

const sessionDeletion: OperationGroup = {
  capabilities: ["delete"],
  methods: Object.values(SESSION_DELETION_METHODS),
  register: ({ service, sessions, turnControl }) => {
    service.registerMethod(SESSION_DELETION_METHODS.deleteSession, async ({ id }: DeleteSessionInput) => {
      await turnControl.interrupt(id);
      const session = await sessions.sessionOnDisk(id);
      await service.withSessionWriter(session, async () => {
        const stillOnDisk = await sessions.sessionOnDisk(id);
        await sessions.removeSession(stillOnDisk);
        await forgetMarks(service.stateDir, id);
        service.appendEvent({ type: "session.deleted", session: id, at: new Date().toISOString() });
      });
    });
  },
};

export default sessionDeletion;
