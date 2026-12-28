// A compaction during a running turn, on the fake Pi: the announced and stored context usage and the transcript.
import { expect, test } from "bun:test";

import type { ModelId } from "harness-bridge";

import { EMPTY_AGENT, readEvents, textMessage, transcriptOf } from "../../src/conformance/subject";
import {
  busyUntilAborted,
  compactContext,
  FAKE_PI_MESSAGE_USAGE,
  FAKE_PI_MODEL,
  fakePiPrompt,
  reply,
} from "../support/fakePi";
import { createFakeSession } from "../support/piSessions";
import { closeIdleProcess, usePi } from "../support/quietService";

const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const COMPACTED_TOKENS = 0;

const home = usePi();

test("a live compaction drops contextUsage with its event, and the live transcript equals the stored one", async () => {
  const session = await createFakeSession(home.engine, { agent: EMPTY_AGENT, workspace: home.workspace });
  const [harness] = await home.engine.harnesses();
  const windowTokens = harness!.models.find((model) => model.id === MODEL)!.contextWindow;
  const events = readEvents(home.engine.events({ session }));

  const prompt = fakePiPrompt(reply("before the compaction"), compactContext("what came before"), busyUntilAborted());
  const turn = await home.engine.send(session, { message: textMessage(prompt) });
  await events.until((event) => event.type === "context.usage" && event.usage.usedTokens === COMPACTED_TOKENS);
  await events.close();
  const announcedUsages = events.seen.flatMap((event) => (event.type === "context.usage" ? [event.usage] : []));

  const compactedUsage = { usedTokens: COMPACTED_TOKENS, windowTokens };
  expect(announcedUsages).toEqual([{ usedTokens: FAKE_PI_MESSAGE_USAGE.totalTokens, windowTokens }, compactedUsage]);
  expect(await home.engine.contextUsage(session)).toEqual(compactedUsage);
  const liveItems = await transcriptOf(home.engine, session);

  await home.engine.interrupt(session);
  expect(await home.engine.awaitTurn(turn)).toMatchObject({ status: "interrupted" });
  await closeIdleProcess(home, session);

  expect(await transcriptOf(home.engine, session)).toEqual(liveItems);
  expect(await home.engine.contextUsage(session)).toEqual(compactedUsage);
});
