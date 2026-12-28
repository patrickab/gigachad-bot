// Renames a session as Pi's own `/name` does: line breaks become spaces, and a blank name rejects `invalid_input`.
import { EngineError } from "harness-bridge";

import { OPERATIONS, RENAME_METHODS } from "../wire/operations";
import { applyRecordedChange } from "./recordedChange";
import type { OperationGroup } from "./sessionMethods";

const rename: OperationGroup = {
  ...OPERATIONS.rename,
  register: ({ service, sessions }) => {
    service.registerMethod(RENAME_METHODS.rename, async (input) => {
      const session = await sessions.sessionOnDisk(input.id);
      const name = input.title.replace(/[\r\n]+/g, " ").trim();
      if (name === "") throw new EngineError("invalid_input", "A session's name must not be blank");
      await applyRecordedChange({ service, sessions }, session, {
        throughPi: async (live) => void (await live.request({ type: "set_session_name", name })),
        entries: [{ type: "session_info", name }],
      });
    });
  },
};

export default rename;
