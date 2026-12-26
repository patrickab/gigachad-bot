// Operation group of context folds and prunes (capabilities `contextFold`, `contextPrune`): pi-context-prune's fold
// and prune records as `context_folded` / `context_pruned` transcript items. It answers no `Engine` operation, so it
// registers no method; it only declares the two capabilities.
// - The items come from the one mapping of a conversation (`transcriptItems.ts`, per record `../contextEdits.ts`):
//   stored from the session file, live from the `Conversation` `liveSession.ts` feeds, so both give the same ids
// - Live, a record is fed as its stored `custom_message` entry (`liveSession.ts`), so an item's `at` is that entry's
//   timestamp; a record that does not resolve gives no item, live as stored
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`.
import { OPERATIONS } from "../wire/operations";
import type { OperationGroup } from "./sessionMethods";

const contextEdits: OperationGroup = { ...OPERATIONS.contextEdits, register: () => {} };

export default contextEdits;
