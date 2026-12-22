// Images of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: a sent image
// reaches Pi inline with the prompt (Pi's user entry holds it), the turn's user item names it, `image` answers its
// bytes while the Pi process runs and after the service restarted without one, an unknown ImageId rejects
// `not_found`, and no process is left after the service stops.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type HarnessId,
  type ImageId,
  type ImageRef,
  type ModelId,
  type SessionId,
  type SessionSummary,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { decodeImageId, encodeImageId } from "../../src/pi/ids";
import { FAKE_PI_MODEL, fakePiNativeCommand, fakePiPrompt, reply } from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const IMAGE_MEDIA_TYPE = "image/png";
const IMAGE_BYTES = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0xff, 0x10, 0x7f]);

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;
let session: SessionSummary;
let sentImage: ImageRef;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-images-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  session = await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

test("pi-bare declares images", async () => {
  const [harness] = await engine.harnesses();
  expect(harness!.capabilities.has("images")).toBe(true);
});

test("a sent image reaches Pi with the prompt and the turn's user item names it", async () => {
  const prompt = fakePiPrompt("what is in this picture?", reply("a picture"));
  const turn = await engine.send(session.id, {
    message: [
      { type: "text", text: prompt },
      { type: "image", mimeType: IMAGE_MEDIA_TYPE, data: IMAGE_BYTES },
    ],
  });
  expect((await engine.awaitTurn(turn)).status).toBe("completed");

  expect(await userEntryImages()).toEqual([
    { type: "image", mimeType: IMAGE_MEDIA_TYPE, data: Buffer.from(IMAGE_BYTES).toString("base64") },
  ]);
  const { items } = await engine.transcript(session.id);
  const userItem = items.find((item) => item.type === "user" && item.turn === turn);
  if (userItem?.type !== "user") throw new Error(`No user item of the turn in ${JSON.stringify(items)}`);
  const imageParts = userItem.content.flatMap((part) => (part.type === "image" ? [part.image] : []));
  expect(imageParts).toEqual([{ id: expect.any(String), mimeType: IMAGE_MEDIA_TYPE }]);
  sentImage = imageParts[0]!;
});

test("image answers the bytes while the session's Pi process runs", async () => {
  expect(new Uint8Array(await engine.image(sentImage.id))).toEqual(IMAGE_BYTES);
});

test("image answers the bytes from the session file once no Pi process runs", async () => {
  await engine.close();
  await stopService(stateDir);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });

  expect(new Uint8Array(await engine.image(sentImage.id))).toEqual(IMAGE_BYTES);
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
    const failure = await engine.image(id).catch((error: unknown) => error);
    expect(failure).toBeInstanceOf(EngineError);
    expect((failure as EngineError).code).toBe("not_found");
  }
});

test("after stopService no process of the test is left", async () => {
  await stopService(stateDir);
  expect(await processesUnder(root)).toEqual([]);
});

/** The image blocks of the user message entry Pi wrote into the session file. */
async function userEntryImages(): Promise<unknown[]> {
  const { stdout } = await execFileAsync("find", [join(agentDir, "sessions"), "-name", `*_${session.id}.jsonl`]);
  const lines = (await readFile(stdout.trim(), "utf8")).split("\n").filter((line) => line !== "");
  const entries = lines.map((line) => JSON.parse(line) as { type: string; message?: { role: string; content: unknown } });
  const userEntry = entries.find((entry) => entry.type === "message" && entry.message?.role === "user");
  const content = (userEntry?.message?.content ?? []) as { type: string }[];
  return content.filter((block) => block.type === "image");
}

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}
