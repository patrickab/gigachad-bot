// Operation group of `resourceUsage` (capability `resourceUsage`): what a session's running Pi process and the
// processes it started used, read from the control group it was started in (`piProcess.ts`). `null` while the session
// has no Pi process, so the figures of an ended one are gone with it.
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `RESOURCE_USAGE_METHODS`.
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
