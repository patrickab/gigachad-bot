// An operation group for `operationGroups.test.ts`, loaded into the Pi service as an extra module: it declares a
// capability no built-in group declares and answers one method from the shared sessions state it is given.
import type { Capability } from "harness-bridge";

import type { OperationGroup } from "../../src/pi/service/sessionMethods";

export const TEST_GROUP_CAPABILITY: Capability = "fileRestore";
export const TEST_GROUP_METHOD = "test.group.sessionCount";

const testGroup: OperationGroup = {
  capabilities: [TEST_GROUP_CAPABILITY],
  methods: [TEST_GROUP_METHOD],
  register: ({ service, sessions }) => {
    service.registerMethod(TEST_GROUP_METHOD, async () => (await sessions.list()).items.length);
  },
};

export default testGroup;
