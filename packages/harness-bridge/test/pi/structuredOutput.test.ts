// Structured output of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs:
// a turn sent with an output schema ends with the value its final message holds (also inside one code fence), or
// fails `output_invalid` / `output_missing`; `awaitTurn` and `turn.ended` agree, a service started again answers the
// same results from the session file, the turn's user item holds exactly the sent text, and no process is left.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type {
  AgentDefinition,
  Engine,
  EngineEvent,
  HarnessId,
  JsonSchema,
  ModelId,
  SessionId,
  TurnId,
  TurnResult,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { FAKE_PI_MODEL, fakePiNativeCommand, fakePiPrompt, reply } from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PGREP_NO_MATCH_EXIT_CODE = 1;
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const VERDICT_SCHEMA: JsonSchema = {
  type: "object",
  properties: { verdict: { type: "string" }, score: { type: "number" } },
  required: ["verdict", "score"],
  additionalProperties: false,
};
const VERDICT = { verdict: "accepted", score: 3 };

type SentTurn = { turn: TurnId; sentText: string; result: TurnResult };

let root: string;
let agentDir: string;
let stateDir: string;
let engine: Engine;
let session: SessionId;
const sentTurns: SentTurn[] = [];

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-structured-output-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  const workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  session = (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

test("a final message that is the JSON value completes with that value as output, also inside one code fence", async () => {
  const plain = await sendWithSchema(JSON.stringify(VERDICT));
  const fenced = await sendWithSchema(`\`\`\`json\n${JSON.stringify(VERDICT, null, 2)}\n\`\`\``);

  expect(plain).toMatchObject({ status: "completed", output: VERDICT });
  expect(fenced).toMatchObject({ status: "completed", output: VERDICT });
});

test("a final message that is no JSON or does not fit the schema fails output_invalid", async () => {
  const notJson = await sendWithSchema("not json at all");
  const notFitting = await sendWithSchema(JSON.stringify({ verdict: 3 }));

  expect(notJson).toMatchObject({ status: "failed", reason: "output_invalid" });
  expect(notFitting).toMatchObject({ status: "failed", reason: "output_invalid" });
});

test("a turn without assistant text fails output_missing", async () => {
  expect(await sendWithSchema("")).toMatchObject({ status: "failed", reason: "output_missing" });
});

test("the turn's user item holds exactly the sent text", async () => {
  expect(await userTextsOf(sentTurns)).toEqual(sentTurns.map(({ sentText }) => sentText));
});

test("a service started again answers the same results and user items from the session file", async () => {
  await engine.close();
  await stopService(stateDir);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });

  const results = await Promise.all(sentTurns.map(({ turn }) => engine.awaitTurn(turn)));
  expect(results).toEqual(sentTurns.map(({ result }) => result));
  expect(await userTextsOf(sentTurns)).toEqual(sentTurns.map(({ sentText }) => sentText));
});

test("after stopService no process of the test is left", async () => {
  await stopService(stateDir);
  expect(await processesUnder(root)).toEqual([]);
});

/** Sends a turn with `VERDICT_SCHEMA` whose final message is `replyText`; its `turn.ended` agrees with `awaitTurn`. */
async function sendWithSchema(replyText: string): Promise<TurnResult> {
  const sentText = fakePiPrompt("judge it", reply(replyText));
  const events = engine.events({ session })[Symbol.asyncIterator]();
  try {
    const turn = await engine.send(session, { message: [{ type: "text", text: sentText }], outputSchema: VERDICT_SCHEMA });
    const result = await engine.awaitTurn(turn);
    expect(await endedResultOf(events, turn)).toEqual(result);
    sentTurns.push({ turn, sentText, result });
    return result;
  } finally {
    await events.return?.();
  }
}

/** The result the `turn.ended` event of `turn` carries. */
async function endedResultOf(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<TurnResult> {
  while (true) {
    const step = await events.next();
    if (step.done) throw new Error(`The events ended before turn ${turn} did`);
    if (step.value.type === "turn.ended" && step.value.turn === turn) return step.value.result;
  }
}

/** The text of each turn's user item, in the order of `turns`. */
async function userTextsOf(turns: readonly SentTurn[]): Promise<string[]> {
  const { items } = await engine.transcript(session);
  return turns.map(({ turn }) => {
    const userItem = items.find((item) => item.type === "user" && item.turn === turn);
    if (userItem?.type !== "user") throw new Error(`No user item of turn ${turn} in ${JSON.stringify(items)}`);
    return userItem.content.map((part) => (part.type === "text" ? part.text : "")).join("");
  });
}

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === PGREP_NO_MATCH_EXIT_CODE) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}
