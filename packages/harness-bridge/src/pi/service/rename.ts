// Operation group of a session's name: `rename` (capability `rename`).
// - Recorded as Pi records its own `/name` (contract `pi-facts`): a `session_info` entry, so Pi's terminal shows the
//   same name; the catalogue reads the latest one as the title and does not count it as activity
// - Made through whoever may write the session file (`recordedChange.ts`)
// - As in Pi, line breaks become spaces and outer blanks are dropped; a name left blank rejects `invalid_input`
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `RENAME_METHODS`.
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
