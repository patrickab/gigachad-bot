// Sets a session's visibility, and creates, forks and lists sessions with one.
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
