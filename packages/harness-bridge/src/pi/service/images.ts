// Operation group of images: `image` by its `ImageId`, and images in a sent message (capability `images`).
// - A sent message's images reach Pi inline with its prompt, steer or queued turn through turn control
//   (`turnControl.ts`); `engine.ts` refuses them while `images` is not declared
// - The bytes live only in the session file's entries: `image` reads them from the session's conversation, live while
//   its Pi process runs, else from the file (`Sessions.conversationOf`); nothing is stored beside the file
// - An `ImageId` names its session (`ids.ts`), so no index is needed; a malformed or unknown one rejects `not_found`
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `IMAGE_METHODS`.
import type { ImageId } from "harness-bridge";

import { decodeImageId } from "../ids";
import type { OperationGroup } from "./sessionMethods";

/** The service method of the `Engine` operation of the same name; input `{ id }` (the `ImageId`). */
export const IMAGE_METHODS = {
  image: "sessions.image",
} as const;

const images: OperationGroup = {
  capabilities: ["images"],
  methods: Object.values(IMAGE_METHODS),
  register: ({ service, sessions }) => {
    service.registerMethod(IMAGE_METHODS.image, async (input: { id: ImageId }) => {
      const { session } = decodeImageId(input.id);
      const conversation = await sessions.conversationOf(session);
      return conversation.image(input.id);
    });
  },
};

export default images;
