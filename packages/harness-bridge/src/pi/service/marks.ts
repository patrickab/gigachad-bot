// Archives and pins sessions. Marks never touch the session file, so neither a running turn nor another Pi delays them.
import type { SessionId } from "harness-bridge";

import { markSession, type SessionMarks } from "../marks";
import { MARK_METHODS, OPERATIONS } from "../wire/operations";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";

const marks: OperationGroup = {
  ...OPERATIONS.marks,
  register: ({ service, sessions }) => {
    service.registerMethod(MARK_METHODS.archive, ({ id, archived }) => markAndAnnounce(service, sessions, id, { archived }));
    service.registerMethod(MARK_METHODS.pin, ({ id, pinned }) => markAndAnnounce(service, sessions, id, { pinned }));
  },
};

export default marks;

export async function markAndAnnounce(
  service: ServiceApi,
  sessions: Sessions,
  id: SessionId,
  change: Partial<SessionMarks>,
): Promise<void> {
  const entry = await sessions.sessionOnDisk(id);
  await markSession(service.stateDir, id, change);
  await sessions.announce(entry);
}
