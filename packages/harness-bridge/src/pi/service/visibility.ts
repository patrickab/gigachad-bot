// Operation group of a session's visibility (capability `visibility`): the calls that bring one into the service.
// - It is one of the session's marks (`../marks.ts`). `sessions.ts` and `fork.ts` store that of a hidden session before
//   its file exists, so neither the catalogue nor an event ever shows it as listed
// - They are methods of their own: an older service rejects them `outdated`, where `sessions.create`, `sessions.fork`
//   and `sessions.list` would ignore the visibility and show the session
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `VISIBILITY_METHODS`.
import { OPERATIONS, VISIBILITY_METHODS } from "../wire/operations";
import { forkSession } from "./fork";
import { markAndAnnounce } from "./marks";
import type { OperationGroup } from "./sessionMethods";

const visibility: OperationGroup = {
  ...OPERATIONS.visibility,
  register: ({ service, sessions }) => {
    service.registerMethod(VISIBILITY_METHODS.setVisibility, ({ id, visibility }) =>
      markAndAnnounce(service, sessions, id, { visibility }),
    );
    service.registerMethod(VISIBILITY_METHODS.createHiddenSession, (input) => sessions.createSession(input));
    service.registerMethod(VISIBILITY_METHODS.forkHidden, (input) => forkSession(service, sessions, input));
    service.registerMethod(VISIBILITY_METHODS.listByVisibility, (options) => sessions.list(options));
  },
};

export default visibility;
