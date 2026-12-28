// Deletes a session (its file, setup, marks and what the service keeps of it, not its workspace or forks), or only
// answers whether that would be refused. A session open in a Pi outside the service is refused `conflict` /
// `open_elsewhere` and stays as it is; else a running turn ends `interrupted` first, then `session.deleted` comes last.
import type { SessionId } from "harness-bridge";

import { forgetMarks } from "../marks";
import { OPERATIONS, SESSION_DELETION_METHODS } from "../wire/operations";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import type { SessionOnDisk } from "./writerLock";

const sessionDeletion: OperationGroup = {
  ...OPERATIONS.sessionDeletion,
  register: ({ service, sessions, turnControl }) => {
    service.registerMethod(SESSION_DELETION_METHODS.requireDeletable, ({ id }) =>
      refuseWhenOpenElsewhere(service, sessions, id),
    );
    service.registerMethod(SESSION_DELETION_METHODS.deleteSession, async ({ id }) => {
      await refuseWhenOpenElsewhere(service, sessions, id);
      await turnControl.interrupt(id);
      // Checks again: a Pi may have opened the session during the interrupt.
      await service.withSessionWriter(await sessionToldByPi(sessions, id), async () => {
        const stillOnDisk = await sessions.sessionOnDisk(id);
        await sessions.removeSession(stillOnDisk);
        await forgetMarks(service.stateDir, id);
        service.appendEvent({ type: "session.deleted", session: id, at: new Date().toISOString() });
      });
    });
  },
};

export default sessionDeletion;

/** Rejects `conflict` / `open_elsewhere` while a Pi outside the service holds the session; waits for no running turn. */
async function refuseWhenOpenElsewhere(service: ServiceApi, sessions: Sessions, id: SessionId): Promise<void> {
  await service.refuseWhenHeldOutside(await sessionToldByPi(sessions, id));
}

/** The session on disk, whose own Pi tells a running turn's writes from another writer's. */
async function sessionToldByPi(sessions: Sessions, id: SessionId): Promise<SessionOnDisk> {
  const session = await sessions.sessionOnDisk(id);
  return { ...session, hasOutsideWrite: () => sessions.hasOutsideWriteToldByPi(id) };
}
