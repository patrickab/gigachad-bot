// Pages through the model requests of a session's current conversation, also of turns that ran before this service.
import { pageOf } from "../../values";
import { MODEL_REQUEST_METHODS, OPERATIONS } from "../wire/operations";
import type { OperationGroup } from "./sessionMethods";

const modelRequests: OperationGroup = {
  ...OPERATIONS.modelRequests,
  register: ({ service, sessions }) => {
    service.registerMethod(MODEL_REQUEST_METHODS.modelRequests, async (input) => {
      const conversation = await sessions.conversationOf(input.id);
      return pageOf(conversation.modelRequests, input);
    });
  },
};

export default modelRequests;
