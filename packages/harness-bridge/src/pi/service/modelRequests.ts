// Operation group of `modelRequests` (capability `modelRequests`): a page of the requests of the session's
// conversation (`Conversation.modelRequests`), so of its current branch and also of sessions that ran before, read
// from their files. The `model.request` events come from `liveSession.ts`.
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `MODEL_REQUEST_METHODS`.
import type { Cursor, SessionId } from "harness-bridge";

import { pageOf } from "../../values";
import type { OperationGroup } from "./sessionMethods";

/** The service method of the `Engine` operation of the same name; input `{ id, cursor?, limit? }`. */
export const MODEL_REQUEST_METHODS = {
  modelRequests: "sessions.modelRequests",
} as const;

const modelRequests: OperationGroup = {
  capabilities: ["modelRequests"],
  methods: [MODEL_REQUEST_METHODS.modelRequests],
  register: ({ service, sessions }) => {
    service.registerMethod(
      MODEL_REQUEST_METHODS.modelRequests,
      async (input: { id: SessionId; cursor?: Cursor; limit?: number }) => {
        const conversation = await sessions.conversationOf(input.id);
        return pageOf(conversation.modelRequests, input);
      },
    );
  },
};

export default modelRequests;
