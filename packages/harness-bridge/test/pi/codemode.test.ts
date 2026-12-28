// Tests that the calls of a codemode script show live and in the transcript as nested items, and that its usage counts
// once.
import { expect, test } from "bun:test";
import { readFile } from "node:fs/promises";

import type { AgentDefinition, RunUsage, SessionId, TurnUsage } from "harness-bridge";

import { EMPTY_AGENT, itemEventsUntilEnded, summedUsage } from "../../src/conformance/subject";
import { stopService } from "../../src/pi/client";
import { parseSessionFile } from "../../src/pi/sessionFile";
import { codemodeToolCall, fakePiPrompt, reply, type FakePiUsage } from "../support/fakePi";
import { connectQuietPi, usePi } from "../support/quietService";
import { createFakeSession, findSessionFile, sendText } from "../support/piSessions";

const CODEMODE_AGENT: AgentDefinition = {
  ...EMPTY_AGENT,
  tools: ["read", "write"],
  extras: { extensions: [], codemode: true },
};
const TURN_TIMEOUT_MS = 30_000;
const NO_FURTHER_CALL_MS = 1_000;
const NESTED_CALL_COUNT = 3;
const COST_DIGITS = 9;

// Binary-exact costs, so a usage counted twice or not at all shows exactly.
function usageOf(input: number, output: number, costUsd: number): FakePiUsage {
  const cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: costUsd };
  return { input, output, cacheRead: 3, cacheWrite: 1, totalTokens: input + output + 4, cost };
}

const WRITE_USAGE = usageOf(1_000, 200, 0.25);
const SCRIPT_USAGE = usageOf(30_000, 4_000, 0.5);
const SCRIPT_TOTAL_USAGE: TurnUsage = {
  inputTokens: 31_000,
  outputTokens: 4_200,
  cacheReadTokens: 6,
  cacheWriteTokens: 2,
  costUsd: 0.75,
};

const home = usePi();

test(
  "a script's calls show live as items naming their parent, equal to the transcript after a restart; its usage counts once",
  async () => {
    const usages: RunUsage[] = [];
    const onUsage = (usage: RunUsage) => {
      usages.push(usage);
      return "continue" as const;
    };
    const session = await createFakeSession(home.engine, { agent: CODEMODE_AGENT, workspace: home.workspace, hooks: { onUsage } });
    const script = codemodeToolCall({
      calls: [
        { kind: "writeFile", path: "notes.txt", content: "hello", usage: WRITE_USAGE },
        { kind: "readFile", path: "notes.txt" },
        { kind: "tool", name: "lookup", input: { key: "missing" }, output: "no such key", isError: true },
      ],
      usage: SCRIPT_USAGE,
      continuesAfterFailure: true,
    });

    const events = home.engine.events({ session })[Symbol.asyncIterator]();
    const turn = await sendText(home.engine, session, fakePiPrompt(script, reply("done")));
    const streamed = await itemEventsUntilEnded(events, turn);
    await events.return?.();
    const result = await home.engine.awaitTurn(turn);
    await Bun.sleep(NO_FURTHER_CALL_MS);
    const liveItemsById = new Map(streamed.map((item) => [item.id, item]));
    const liveItems = [...liveItemsById.values()].filter((item) => item.turn === turn);

    await home.engine.close();
    await stopService(home.stateDir);
    home.engine = await connectQuietPi(home);
    const { items: storedItems } = await home.engine.transcript(session);

    expect(liveItems).toEqual(storedItems.filter((item) => item.turn === turn));
    const toolItems = liveItems.filter((item) => item.type === "tool_call" || item.type === "tool_result");
    const scriptCall = toolItems.find((item) => item.type === "tool_call" && item.name === "codemode");
    const nestedItems = toolItems.filter((item) => item.callId !== scriptCall?.callId);
    expect(nestedItems.filter((item) => item.type === "tool_call")).toHaveLength(NESTED_CALL_COUNT);
    expect(nestedItems.every((item) => item.parentCallId === scriptCall?.callId)).toBe(true);

    const expectedUsage = summedUsage([...(await assistantUsagesOf(session)), SCRIPT_TOTAL_USAGE]);
    // The engine sums in message order, the expectation in another: costs agree to rounding only.
    const usageWithCostCloseTo = { ...expectedUsage, costUsd: expect.closeTo(expectedUsage.costUsd!, COST_DIGITS) };
    expect(result).toEqual({ status: "completed", usage: usageWithCostCloseTo });
    expect(usages.at(-1)).toMatchObject({ turn, run: usageWithCostCloseTo });
  },
  TURN_TIMEOUT_MS,
);

async function assistantUsagesOf(session: SessionId): Promise<TurnUsage[]> {
  const { entries } = parseSessionFile(await readFile(await findSessionFile(home.agentDir, session)));
  return entries.flatMap((entry) => {
    if (entry.type !== "message" || entry.message.role !== "assistant") return [];
    const { input, output, cacheRead, cacheWrite, cost } = entry.message.usage;
    const costUsd = cost?.total ?? null;
    return [{ inputTokens: input, outputTokens: output, cacheReadTokens: cacheRead, cacheWriteTokens: cacheWrite, costUsd }];
  });
}
