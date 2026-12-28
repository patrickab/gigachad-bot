// Operation group of a session's visibility: sets it on an existing session.
import { OPERATIONS, VISIBILITY_METHODS } from "../wire/operations";
import { markAndAnnounce } from "./marks";
import type { OperationGroup } from "./sessionMethods";

const visibility: OperationGroup = {
  ...OPERATIONS.visibility,
  register: ({ service, sessions }) => {
    service.registerMethod(VISIBILITY_METHODS.setVisibility, ({ id, visibility }) =>
      markAndAnnounce(service, sessions, id, { visibility }),
    );
  },
};

export default visibility;
