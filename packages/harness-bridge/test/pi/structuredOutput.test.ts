// Tests what a turn with an output schema keeps in Pi's session file: its result and the sent text, also after a
// service restart.
import { beforeAll, expect, test } from "bun:test";
import type { JsonSchema, SessionId, TurnId, TurnResult } from "harness-bridge";

import { EMPTY_AGENT, endedResultOf } from "../../src/conformance/subject";
import { stopService } from "../../src/pi/client";
import { fakePiPrompt, reply } from "../support/fakePi";
import { connectQuietPi, usePi } from "../support/quietService";
import { createFakeSession } from "../support/piSessions";

const VERDICT_SCHEMA: JsonSchema = {
  type: "object",
  properties: { verdict: { type: "string" }, score: { type: "number" } },
  required: ["verdict", "score"],
  additionalProperties: false,
};
const VERDICT = { verdict: "accepted", score: 3 };

type SentTurn = { turn: TurnId; sentText: string; result: TurnResult };

const home = usePi();
let session: SessionId;
let fencedResult: TurnResult;
const sentTurns: SentTurn[] = [];

// Every kind of result, so that the restart test reads each one from the file.
beforeAll(async () => {
  session = await createFakeSession(home.engine, { agent: EMPTY_AGENT, workspace: home.workspace });
  fencedResult = await sendWithSchema(`\`\`\`json\n${JSON.stringify(VERDICT, null, 2)}\n\`\`\``);
  for (const replyText of [JSON.stringify(VERDICT), "not json at all", JSON.stringify({ verdict: 3 }), ""]) {
    await sendWithSchema(replyText);
  }
});

test("a final message that is the JSON value inside one code fence completes with that value as output", () => {
  expect(fencedResult).toMatchObject({ status: "completed", output: VERDICT });
});

test("the turn's user item holds exactly the sent text", async () => {
  expect(await userTextsOf(sentTurns)).toEqual(sentTurns.map(({ sentText }) => sentText));
});

test("a service started again answers the same results and user items from the session file", async () => {
  await home.engine.close();
  await stopService(home.stateDir);
  home.engine = await connectQuietPi(home);

  const results = await Promise.all(sentTurns.map(({ turn }) => home.engine.awaitTurn(turn)));
  expect(results).toEqual(sentTurns.map(({ result }) => result));
  expect(await userTextsOf(sentTurns)).toEqual(sentTurns.map(({ sentText }) => sentText));
});

async function sendWithSchema(replyText: string): Promise<TurnResult> {
  const sentText = fakePiPrompt("judge it", reply(replyText));
  const events = home.engine.events({ session })[Symbol.asyncIterator]();
  try {
    const turn = await home.engine.send(session, { message: [{ type: "text", text: sentText }], outputSchema: VERDICT_SCHEMA });
    const result = await home.engine.awaitTurn(turn);
    expect(await endedResultOf(events, turn)).toEqual(result);
    sentTurns.push({ turn, sentText, result });
    return result;
  } finally {
    await events.return?.();
  }
}

async function userTextsOf(turns: readonly SentTurn[]): Promise<string[]> {
  const { items } = await home.engine.transcript(session);
  return turns.map(({ turn }) => {
    const userItem = items.find((item) => item.type === "user" && item.turn === turn);
    if (userItem?.type !== "user") throw new Error(`No user item of turn ${turn} in ${JSON.stringify(items)}`);
    return userItem.content.map((part) => (part.type === "text" ? part.text : "")).join("");
  });
}
