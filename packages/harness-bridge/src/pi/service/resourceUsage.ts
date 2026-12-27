// What a session's running Pi process and the processes it started used; `null` while the session has none.
import { OPERATIONS, RESOURCE_USAGE_METHODS } from "../wire/operations";
import type { OperationGroup } from "./sessionMethods";

const resourceUsage: OperationGroup = {
  ...OPERATIONS.resourceUsage,
  register: ({ service, sessions }) => {
    service.registerMethod(RESOURCE_USAGE_METHODS.resourceUsage, async ({ id }) => {
      await sessions.getSession(id);
      return sessions.liveSessionOf(id)?.resourceUsage() ?? null;
    });
  },
};

export default resourceUsage;
