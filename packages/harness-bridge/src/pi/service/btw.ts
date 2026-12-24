// Operation group of `btw` and `handoff` (which `engine.ts` asks through `btw`): one question to the session's model with the session's whole context,
// outside its conversation.
// - The session's Pi process asks it (`BTW_COMMAND` of `piExtension.ts`, which says how the request reuses the prompt
//   cache) and writes the answer to a file of its own under `<stateDir>/btw/`, read and removed here
// - Works beside a running turn; on an idle session the Pi process is started when none runs, as `commands.ts` does.
//   The writer lock is held for that start only: asking writes nothing to the session file, so a turn can start meanwhile
// - A Pi process that ends while it answers (idle close, `setAgent`, a crash) gives `failed`
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `BTW_METHODS`.
import { randomUUID } from "node:crypto";
import { mkdir, readFile, rm } from "node:fs/promises";
import { join } from "node:path";

import type { BtwResult, JsonSchema, SessionId, TurnUsage } from "harness-bridge";

import { BTW_COMMAND, type BtwAnswer, type BtwCommandInput } from "../piExtension";
import { outputOf, outputRequestPrompt } from "../structuredOutput";
import { addUsage } from "../transcriptItems";
import type { LiveSession } from "./liveSession";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import { piImagesOf, type WireImage } from "./turnControl";

/** The service method of the `Engine` operation of the same name. */
export const BTW_METHODS = { btw: "sessions.btw" } as const;

export type BtwInput = { id: SessionId; text: string; images: WireImage[]; outputSchema?: JsonSchema };

const ANSWERS_DIRECTORY = "btw";
const NO_TOOLS_NOTE = "Answer from what you already know, without calling a tool: this question and its answer are not kept in the conversation.";

const btw: OperationGroup = {
  capabilities: ["btw", "handoff"],
  methods: Object.values(BTW_METHODS),
  register: async ({ service, sessions }) => {
    const answersDirectory = join(service.stateDir, ANSWERS_DIRECTORY);
    // Answers a stopped service never read.
    await rm(answersDirectory, { recursive: true, force: true });
    service.registerMethod(BTW_METHODS.btw, (input: BtwInput) => ask(sessions, answersDirectory, input));
  },
};

export default btw;

async function ask(sessions: Sessions, answersDirectory: string, input: BtwInput): Promise<BtwResult> {
  const question = `${input.text}\n\n${NO_TOOLS_NOTE}`;
  const text = input.outputSchema === undefined ? question : outputRequestPrompt(question, input.outputSchema);
  const live = await askableSession(sessions, input.id);
  await mkdir(answersDirectory, { recursive: true });
  const answerFile = join(answersDirectory, `${randomUUID()}.json`);
  const command: BtwCommandInput = { content: [{ type: "text", text }, ...piImagesOf(input.images)], answerFile };
  try {
    await live.request({ type: "prompt", message: `/${BTW_COMMAND} ${JSON.stringify(command)}` });
    return resultOf(JSON.parse(await readFile(answerFile, "utf8")) as BtwAnswer, input.outputSchema);
  } catch (error) {
    return failed("error", error instanceof Error ? error.message : String(error), null);
  } finally {
    await rm(answerFile, { force: true });
  }
}

/** The session's Pi process: a running turn's as it is, else one that holds the file as it now reads. */
async function askableSession(sessions: Sessions, id: SessionId): Promise<LiveSession> {
  const live = sessions.liveSessionOf(id);
  if (live !== undefined && sessions.runningTurnOf(id) !== undefined) return live;
  return sessions.writeThroughPi(id, async (started) => started);
}

function resultOf(answer: BtwAnswer, schema: JsonSchema | undefined): BtwResult {
  if ("error" in answer) return failed("error", answer.error, null);
  const { content, stopReason, errorMessage, usage: piUsage } = answer.message;
  const usage: TurnUsage = { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: null };
  addUsage(usage, piUsage);

  const calledTool = content.find((block) => block.type === "toolCall");
  if (calledTool !== undefined) return failed("tool_call", `The model called ${calledTool.name} instead of answering`, usage);
  if (stopReason !== "stop") return failed("error", errorMessage ?? `The answer ended early: ${stopReason}`, usage);
  const text = content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("").trim();
  if (text === "") return failed("output_missing", "The model answered no text", usage);
  if (schema === undefined) return { status: "completed", text, usage };
  const output = outputOf(text, schema);
  if ("problem" in output) return failed("output_invalid", `The answer is not JSON valid against its schema: ${output.problem}`, usage);
  return { status: "completed", text, output: output.value, usage };
}

function failed(reason: Extract<BtwResult, { status: "failed" }>["reason"], message: string, usage: TurnUsage | null): BtwResult {
  return { status: "failed", reason, message, usage };
}
