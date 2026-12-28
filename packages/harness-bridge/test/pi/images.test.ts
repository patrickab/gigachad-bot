// Tests that a sent image reaches Pi and that the engine answers its bytes by id, with and without a Pi process.
import { beforeAll, expect, test } from "bun:test";
import { readFile } from "node:fs/promises";

import type { ImageId, ImageRef, SessionId } from "harness-bridge";

import { EMPTY_AGENT, rejectionOf } from "../../src/conformance/subject";
import { stopService } from "../../src/pi/client";
import { decodeImageId, encodeImageId } from "../../src/pi/ids";
import { parseSessionFile } from "../../src/pi/sessionFile";
import { fakePiPrompt, reply } from "../support/fakePi";
import { connectQuietPi, usePi } from "../support/quietService";
import { createFakeSession, findSessionFile } from "../support/piSessions";

const IMAGE_MEDIA_TYPE = "image/png";
const IMAGE_BYTES = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0xff, 0x10, 0x7f]);

const home = usePi();
let session: SessionId;
let sentImage: ImageRef;

beforeAll(async () => {
  session = await createFakeSession(home.engine, { agent: EMPTY_AGENT, workspace: home.workspace });
});

test("a sent image reaches Pi with the prompt and the turn's user item names it", async () => {
  const prompt = fakePiPrompt("what is in this picture?", reply("a picture"));
  const turn = await home.engine.send(session, {
    message: [
      { type: "text", text: prompt },
      { type: "image", mimeType: IMAGE_MEDIA_TYPE, data: IMAGE_BYTES },
    ],
  });
  expect((await home.engine.awaitTurn(turn)).status).toBe("completed");

  expect(await userEntryImages()).toEqual([
    { type: "image", mimeType: IMAGE_MEDIA_TYPE, data: Buffer.from(IMAGE_BYTES).toString("base64") },
  ]);
  const { items } = await home.engine.transcript(session);
  const userItem = items.find((item) => item.type === "user" && item.turn === turn);
  if (userItem?.type !== "user") throw new Error(`No user item of the turn in ${JSON.stringify(items)}`);
  const imageParts = userItem.content.flatMap((part) => (part.type === "image" ? [part.image] : []));
  expect(imageParts).toEqual([{ id: expect.any(String), mimeType: IMAGE_MEDIA_TYPE }]);
  sentImage = imageParts[0]!;
});

test("image answers the bytes while the session's Pi process runs", async () => {
  expect(new Uint8Array(await home.engine.image(sentImage.id))).toEqual(IMAGE_BYTES);
});

test("image answers the bytes from the session file once no Pi process runs", async () => {
  await home.engine.close();
  await stopService(home.stateDir);
  home.engine = await connectQuietPi(home);

  expect(new Uint8Array(await home.engine.image(sentImage.id))).toEqual(IMAGE_BYTES);
});

test("image rejects not_found for an unknown ImageId", async () => {
  const { session: sessionId, itemId } = decodeImageId(sentImage.id);
  const unknownIds = [
    "not an image id" as ImageId,
    encodeImageId(sessionId, itemId, 1),
    encodeImageId(sessionId, "unknown-item", 0),
    encodeImageId("unknown-session" as SessionId, itemId, 0),
  ];

  for (const id of unknownIds) {
    expect((await rejectionOf(home.engine.image(id))).code).toBe("not_found");
  }
});

async function userEntryImages(): Promise<unknown[]> {
  const { entries } = parseSessionFile(await readFile(await findSessionFile(home.agentDir, session)));
  const [userMessage] = entries.flatMap((entry) => (entry.type === "message" && entry.message.role === "user" ? [entry.message] : []));
  const content = userMessage?.content;
  return Array.isArray(content) ? content.filter((block) => block.type === "image") : [];
}
