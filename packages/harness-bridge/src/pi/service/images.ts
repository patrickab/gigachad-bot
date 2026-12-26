// Operation group of images: `image` by its `ImageId`, and images in a sent message (capability `images`).
// - A sent message's images reach Pi inline with its prompt, steer or queued turn through turn control
//   (`turnControl.ts`); `engine.ts` refuses them while `images` is not declared
// - The bytes live only in the session file's entries: `image` reads them from the session's conversation, live while
//   its Pi process runs, else from the file (`Sessions.conversationOf`); nothing is stored beside the file
// - An `ImageId` names its session (`ids.ts`), so no index is needed; a malformed or unknown one rejects `not_found`
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `IMAGE_METHODS`.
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
