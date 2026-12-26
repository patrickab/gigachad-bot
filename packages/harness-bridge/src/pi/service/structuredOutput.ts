// Operation group of structured output: `send` with an `outputSchema` (capability `structuredOutput`).
// - It has no method of its own: `engine.ts` passes the schema on in turn control's `send` (`SendInput.outputSchema`
//   of `../wire/operations.ts`), and `turnControl.ts` appends it to the prompt; the turn's result reads it back from the session file
//   (`../structuredOutput.ts`, `../transcriptItems.ts`)
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`.
import { OPERATIONS } from "../wire/operations";
import type { OperationGroup } from "./sessionMethods";

const structuredOutput: OperationGroup = { ...OPERATIONS.structuredOutput, register: () => {} };

export default structuredOutput;
