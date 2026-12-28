// Answers an image of a session by its `ImageId`; the image's bytes are stored only in the session file.
import { decodeImageId } from "../ids";
import { IMAGE_METHODS, OPERATIONS } from "../wire/operations";
import type { OperationGroup } from "./sessionMethods";

const images: OperationGroup = {
  ...OPERATIONS.images,
  register: ({ service, sessions }) => {
    service.registerMethod(IMAGE_METHODS.image, async (input) => {
      const { session } = decodeImageId(input.id);
      const conversation = await sessions.conversationOf(session);
      return conversation.image(input.id);
    });
  },
};

export default images;
