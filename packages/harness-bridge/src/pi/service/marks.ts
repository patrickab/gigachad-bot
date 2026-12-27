// Operation group of `archive` and `pin` (capabilities `archive`, `pin`): setting and clearing a session's marks.
// - Refuses an unknown session `not_found`; then stores the mark (`../marks.ts`, in `stateDir`) and announces the
//   session (`session.updated` with its summary as marked)
// - Takes no writer lock: marks never touch the session file, so a running turn or a terminal Pi holding the session
//   neither delays nor refuses them
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `MARK_METHODS`.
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

/** Sets `change` on the session `id` and announces it as marked; also `setVisibility` of `visibility.ts`. */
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
