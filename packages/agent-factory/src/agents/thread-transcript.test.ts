/**
 * The one reader of a session's entries (`agentSessionEntries`) on the Pi engine with harness-bridge's fake native
 * Pi: a thread's transcript in Pi's shapes, merged in time order with its session file's factory entries; and a followed
 * thread's events and run facts (`ThreadFollower`), how much of the thread it reads for them, that it cancels the
 * thread's dialogs, and when it writes the session's activity marker and news file.
 * - `testOnThread` gives each case its own engine and a thread recorded as its session's
 * - No launch is recorded here, so prices are counted in the unscoped facts' file: `readRunFacts` shows them on launches only
 */
import { expect, test } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { AgentContract } from "agent-definitions/contracts";
import type { Engine, HarnessId, ModelId, SessionId, TurnId, TurnUsage } from "harness-bridge";
import { obj, str } from "harness-bridge/schema";
import { askDialog, busyUntilAborted, codemodeToolCall, compactContext, failingTurn, fakePiPrompt, pruneToolCalls, reply, revealSteer, streamedText, toolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { connectEngine } from "../base/engine.ts";
import { factoryHome } from "../base/home.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { agentConfigPath } from "../base/settings.ts";
import { readJsonl } from "../base/util.ts";
import { fakePiEngine, until } from "../base/base-test-kit.ts";
import { caseDir, useCoreFixture } from "../task/core-test-kit.ts";
import type { AgentSession } from "./agent-contexts.ts";
import { recordSessionThread } from "./agent-runs.ts";
import { sessionUsage } from "./metrics.ts";
import type { PiEvent } from "../base/pi-events.ts";
import { readToolFailures } from "./tool-failures.ts";
import { agentSessionEntries, askThreadFor, threadActivityPath, ThreadFollower, threadNewsPath } from "./thread-transcript.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 60_000;
/** File times come from the kernel's coarse clock and may lie this far before `Date.now()`. */
const FILE_TIME_STEP_MS = 20;
/** The least time between two activity marks. */
const ACTIVITY_INTERVAL_MS = 10_000;
const NO_AGENT = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const CODEMODE_AGENT = { ...NO_AGENT, extras: { extensions: [], codemode: true } };

type Entry = Record<string, unknown>;
const messageOf = (entry: Entry) => entry.message as { role: string; stopReason?: string; content: { type: string; text?: string }[] };

const recordedPrices = async () => (await readJsonl<Entry>(join(factoryHome(), "run-facts", "unscoped.jsonl"))).filter((fact) => fact.fact === "prices");

const contextTokensOf = ({ inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens }: TurnUsage) => inputTokens + outputTokens + cacheReadTokens + cacheWriteTokens;

type ThreadCase = { engine: Engine; thread: SessionId; session: AgentSession; workspace: string };

/** A test with an engine of its own and a new thread of `agent` recorded as its session's; the engine stops also when `body` fails. */
function testOnThread(title: string, body: (threadCase: ThreadCase) => Promise<void>, agent: Parameters<Engine["createSession"]>[0]["agent"] = NO_AGENT): void {
  test(
    title,
    async () => {
      const pi = fakePiEngine(caseDir);
      try {
        writeFileSync(agentConfigPath(), pi.agentsYaml());
        const engine = (await connectEngine(() => {}))!;
        const workspace = join(caseDir, "workspace");
        const session = { dir: join(caseDir, "session"), id: "session-id" };
        mkdirSync(workspace, { recursive: true });
        mkdirSync(session.dir, { recursive: true });
        const thread = (await engine.createSession({ agent, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
        await recordSessionThread(session, thread);
        await body({ engine, thread, session, workspace });
      } finally {
        await pi.stop();
      }
    },
    ENGINE_TEST_TIMEOUT_MS,
  );
}

testOnThread(
  "a thread session's entries: its transcript as Pi messages between its file's factory entries, each turn's usage once, a failed turn ending in an error",
  async ({ engine, thread, session, workspace }) => {
    const logPath = join(session.dir, `2025-01-01T00-00-00-000Z_${session.id}.jsonl`);
    const factoryEntry = (customType: string) => `${JSON.stringify({ type: "custom", customType, data: {}, timestamp: new Date().toISOString() })}\n`;
    writeFileSync(logPath, `${JSON.stringify({ type: "session", id: session.id, timestamp: new Date().toISOString(), cwd: workspace })}\n`);
    const answered = await engine.awaitTurn(await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(reply("FIRST ANSWER")) }] }));
    appendFileSync(logPath, factoryEntry("factory-round"));
    await engine.awaitTurn(await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(failingTurn("provider down")) }] }));

    const entries = await agentSessionEntries(session);
    const shapes = entries.map((entry) => (entry.type === "message" ? `${messageOf(entry).role}:${messageOf(entry).stopReason ?? ""}` : String(entry.customType ?? entry.type)));
    expect(shapes).toEqual(["session", "user:", "assistant:stop", "factory-round", "user:", "assistant:error"]);
    expect(messageOf(entries[2]).content).toEqual([{ type: "text", text: "FIRST ANSWER" }]);
    expect(entries.at(-1)!.message).toMatchObject({ errorMessage: expect.any(String) });

    const turnUsage = (answered as { usage: TurnUsage }).usage;
    expect(turnUsage.outputTokens).toBeGreaterThan(0);
    const failedRequest = (await engine.modelRequests(thread)).items.at(-1)!.usage!;
    expect(sessionUsage(entries)).toMatchObject({ input: turnUsage.inputTokens + failedRequest.inputTokens, output: turnUsage.outputTokens + failedRequest.outputTokens });
  },
);

const TITLE: AgentContract<{ title: string }> = {
  name: "title",
  description: "The title of the work.",
  schema: obj({ title: str() }),
};

testOnThread(
  "a thread asked for a contract's value: typed, its session's activity marked, nothing added to its conversation, its usage counted; null, logged, for an answer that does not fit or a failed request",
  async ({ engine, thread, session }) => {
    await engine.awaitTurn(await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(reply("DONE")) }] }));
    const entries = await agentSessionEntries(session);
    const logged: string[] = [];
    const ask = (step: ReturnType<typeof reply>) => askThreadFor(engine, session, TITLE, fakePiPrompt(step), (line) => logged.push(line));

    expect(existsSync(threadActivityPath(session.id))).toBe(false);
    expect(await ask(reply('{"title":"Changelog"}'))).toEqual({ title: "Changelog" });
    expect(existsSync(threadActivityPath(session.id))).toBe(true);
    const afterAsking = await agentSessionEntries(session);
    expect(afterAsking.filter((entry) => entry.type === "message")).toEqual(entries.filter((entry) => entry.type === "message"));
    expect(sessionUsage(afterAsking).output).toBeGreaterThan(sessionUsage(entries).output);
    expect(logged).toEqual([]);

    expect(await ask(reply('{"title":1}'))).toBeNull();
    expect(logged).toHaveLength(1);

    expect(await ask(failingTurn("provider down"))).toBeNull();
    expect(logged.at(-1)).toContain("provider down");
  },
);

testOnThread(
  "a followed turn of several requests: one message per request with its own usage, each event once and before the turn ended, its run facts recorded; a failed turn's usage counts",
  async ({ engine, thread, session }) => {
    const events: PiEvent[] = [];
    const follower = await ThreadFollower.follow(engine, thread, { agent: { session: session.id, role: "scout", plan: null }, isNewThread: true, onEvent: (event) => void events.push(event) });
    const endedMessages = () => events.filter((event) => event.type === "message_end").map((event) => event.message as { role: string; usage?: { output: number } });
    const turn = await engine.send(thread, {
      message: [{ type: "text", text: fakePiPrompt(
        toolCall({ name: "mcp__factory__git", input: { args: ["log"] }, output: "broken", isError: true }),
        codemodeToolCall({ calls: [{ kind: "tool", name: "lookup", input: { key: "x" }, output: "nested broke", isError: true }], continuesAfterFailure: true }),
        pruneToolCalls("PRUNED"),
        reply("DONE"),
        compactContext("SUMMARY"),
        busyUntilAborted(),
      ) }],
    });
    await until(() => endedMessages().filter((message) => message.role === "assistant").length === 3);
    expect((await engine.getSession(thread)).status).toBe("running");
    await engine.interrupt(thread);
    const runEvents = await follower.endRun(turn, await engine.awaitTurn(turn));
    const failed = await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(failingTurn("provider down")) }] });
    await follower.endRun(failed, await engine.awaitTurn(failed));
    await follower.close();

    const requests = (await engine.modelRequests(thread)).items;
    const answers = endedMessages().filter((message) => message.role === "assistant");
    expect(answers.map((message) => message.usage?.output)).toEqual(requests.map((request) => request.usage?.outputTokens));
    const entries = await agentSessionEntries(session);
    expect(entries.map((entry) => entry.message)).toEqual(endedMessages());
    expect(sessionUsage(entries).output).toBe(requests.reduce((sum, request) => sum + (request.usage?.outputTokens ?? 0), 0));
    expect(requests.at(-1)).toMatchObject({ outcome: "failed", usage: expect.anything() });
    expect(runEvents.filter((event) => event.type === "tool_execution_end").map((event) => event.toolName)).toEqual(["git", "lookup", "codemode"]);

    const failures = await readToolFailures(null);
    expect(failures.map((failure) => failure.tool).sort()).toEqual(["git", "lookup"]);
    const facts = await readRunFacts("all");
    expect(facts.contextChanges.map((change) => change.tool)).toEqual(["context_prune", "compaction"]);
    // The prune lies between the codemode call's request and the one of the reply.
    const [, beforePrune, afterPrune] = requests.map((request) => request.usage!);
    expect(facts.contextChanges[0]).toMatchObject({ beforeTokens: contextTokensOf(beforePrune), afterTokens: contextTokensOf(afterPrune) });
    // USD per million tokens, from the fake's first message: 0.0006 USD for 120 input, 0.0009 for 45 output,
    // 0.00003 for 30 cache read and 0.00004 for 7 cache write tokens.
    expect((await recordedPrices()).map((fact) => fact.prices)).toEqual([{ input: 5, output: 20, cacheRead: 1, cacheWrite: 5.714286 }]);
  },
  CODEMODE_AGENT,
);

testOnThread(
  "a dialog an extension opens in a followed thread is cancelled and the turn goes on to its end",
  async ({ engine, thread, session }) => {
    const ask = () => engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(askDialog({ kind: "confirm", title: "Go on?", message: "" })) }] });
    const follow = () => ThreadFollower.follow(engine, thread, { agent: { session: session.id, role: "scout", plan: null }, isNewThread: false, onEvent: () => {} });

    /** The fake Pi answers with what it was told: the dialog's value, or `cancelled`. */
    const lastAnswer = async () => (await engine.transcript(thread)).items.findLast((item) => item.type === "assistant");

    // Opened while followed, and opened before the follower: the thread's first turn may ask before it is watched.
    const follower = await follow();
    expect(await engine.awaitTurn(await ask())).toMatchObject({ status: "completed" });
    expect(await lastAnswer()).toMatchObject({ text: "cancelled" });
    await follower.close();
    const unwatched = await ask();
    await until(async () => (await engine.pendingDialogs(thread)).length === 1);
    const lateFollower = await follow();
    expect(await engine.awaitTurn(unwatched)).toMatchObject({ status: "completed" });
    expect(await lastAnswer()).toMatchObject({ turn: unwatched, text: "cancelled" });
    await lateFollower.close();
  },
);

testOnThread(
  "a turn an injection opened, whose model request fails, delivers its error once and leaves the next turn's requests counted",
  async ({ engine, thread, session }) => {
    const events: PiEvent[] = [];
    const follower = await ThreadFollower.follow(engine, thread, { agent: { session: session.id, role: "scout", plan: null }, isNewThread: true, onEvent: (event) => void events.push(event) });
    const endRun = async (turn: TurnId) => follower.endRun(turn, await engine.awaitTurn(turn));
    const send = (text: string) => engine.send(thread, { message: [{ type: "text", text }] });
    await endRun(await send(fakePiPrompt(reply("ONE"))));

    const injection = await engine.injectContext(thread, { text: fakePiPrompt(failingTurn("provider down")), summary: "a notice", outcome: "info", source: { kind: "consumer", name: "test" }, react: true });
    await endRun((injection as { turn: TurnId }).turn);
    await endRun(await send(fakePiPrompt(reply("TWO"))));
    await follower.close();

    const answers = events.filter((event) => event.type === "message_end").map((event) => event.message as Entry).filter((message) => message.role === "assistant");
    expect(answers.map((message) => message.stopReason)).toEqual(["stop", "error", "stop"]);
  },
);

testOnThread("a follower does not read a running turn's delivered calls again", async ({ engine, thread, session }) => {
  const noting = notingReads(engine);
  const events: PiEvent[] = [];
  const follower = await ThreadFollower.follow(noting.engine, thread, { agent: { session: session.id, role: "scout", plan: null }, isNewThread: true, onEvent: (event) => void events.push(event) });

  const calls = Array.from({ length: 20 }, (_, index) => toolCall({ name: "bash", input: { command: `echo ${index}` }, output: `${index}` }));
  const turn = await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(...calls, busyUntilAborted()) }] });
  await until(() => events.filter((event) => event.type === "tool_execution_end").length === calls.length);
  noting.reads.longestPage = 0;
  await engine.interrupt(thread);
  await follower.endRun(turn, await engine.awaitTurn(turn));
  await follower.close();

  expect(noting.reads.longestPage).toBeLessThan(calls.length);
});

testOnThread(
  "a follower writes its session's news file and activity marker at the first news, within the marker's interval only the news file again, and both when the run ends and it closes",
  async ({ engine, thread, session }) => {
    const markerPath = threadActivityPath(session.id);
    const newsPath = threadNewsPath(session.id);
    const markedAt = () => statSync(markerPath).mtimeMs;
    const newsAt = () => statSync(newsPath).mtimeMs;
    const itemTimes = async () => (await engine.transcript(thread)).items.map((item) => Date.parse(item.at));

    const events: PiEvent[] = [];
    const follower = await ThreadFollower.follow(engine, thread, { agent: { session: session.id, role: "scout", plan: null }, isNewThread: false, onEvent: (event) => void events.push(event) });
    expect(existsSync(markerPath)).toBe(false);
    expect(existsSync(newsPath)).toBe(false);

    const calls = Array.from({ length: 20 }, (_, index) => toolCall({ name: "bash", input: { command: `echo ${index}` }, output: `${index}` }));
    const turn = await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(...calls, busyUntilAborted()) }] });
    let firstMarkAt: number | undefined;
    const newsWrites: number[] = [];
    await until(() => {
      if (existsSync(markerPath)) firstMarkAt ??= markedAt();
      if (existsSync(newsPath) && newsWrites.at(-1) !== newsAt()) newsWrites.push(newsAt());
      return newsWrites.length > 1;
    });
    const [firstNewsAt] = await itemTimes();
    expect(firstMarkAt! - firstNewsAt).toBeLessThan(ACTIVITY_INTERVAL_MS);
    expect(newsWrites[1] - newsWrites[0]).toBeLessThan(ACTIVITY_INTERVAL_MS);
    await until(async () => {
      const isBurstOver = events.filter((event) => event.type === "tool_execution_end").length === calls.length;
      return isBurstOver && newsAt() + FILE_TIME_STEP_MS >= Math.max(...(await itemTimes()));
    });
    expect(markedAt()).toBe(firstMarkAt!);

    const expectBothWrittenSince = (time: number) => {
      expect(markedAt()).toBeGreaterThan(time - FILE_TIME_STEP_MS);
      expect(newsAt()).toBeGreaterThan(time - FILE_TIME_STEP_MS);
    };
    await engine.interrupt(thread);
    const result = await engine.awaitTurn(turn);
    const beforeRunEnd = Date.now();
    await follower.endRun(turn, result);
    expectBothWrittenSince(beforeRunEnd);
    await Bun.sleep(2 * FILE_TIME_STEP_MS);
    const beforeClose = Date.now();
    await follower.close();
    expectBothWrittenSince(beforeClose);
  },
);

/** `engine`, noting the longest page it answered and the turns whose result it was asked for. */
function notingReads(engine: Engine) {
  const reads = { longestPage: 0, awaitedTurns: new Set<TurnId>() };
  const noted = async <Answer extends { items: unknown[] }>(page: Promise<Answer>) => {
    const answer = await page;
    reads.longestPage = Math.max(reads.longestPage, answer.items.length);
    return answer;
  };
  const overrides: Partial<Engine> = {
    transcript: (id, options) => noted(engine.transcript(id, options)),
    modelRequests: (id, options) => noted(engine.modelRequests(id, options)),
    awaitTurn: (turn) => {
      reads.awaitedTurns.add(turn);
      return engine.awaitTurn(turn);
    },
  };
  return { engine: Object.assign(Object.create(engine) as Engine, overrides), reads };
}

testOnThread(
  "a follower of a thread with history reads only what is new, and delivers it as a whole read gives it: nested calls, a steer, a prune, a failed turn",
  async ({ engine, thread, session }) => {
    const send = (text: string, delivery?: "steer") => engine.send(thread, { message: [{ type: "text", text }], delivery });
    const wholeMessages = async () => (await agentSessionEntries(session)).map((entry) => entry.message);

    const earlierCalls = Array.from({ length: 30 }, (_, index) => toolCall({ name: "bash", input: { command: `echo ${index}` }, output: `${index}` }));
    const firstTurn = await send(fakePiPrompt(...earlierCalls, pruneToolCalls("PRUNED EARLIER"), reply("EARLIER")));
    await engine.awaitTurn(firstTurn);
    await engine.awaitTurn(await send(fakePiPrompt(failingTurn("provider down"))));
    const earlierMessageCount = (await wholeMessages()).length;
    const earlierItemCount = (await engine.transcript(thread)).items.length;

    const noting = notingReads(engine);
    const events: PiEvent[] = [];
    const follower = await ThreadFollower.follow(noting.engine, thread, { agent: { session: session.id, role: "scout", plan: null }, isNewThread: false, onEvent: (event) => void events.push(event) });
    noting.reads.longestPage = 0;

    const turn = await send(fakePiPrompt(
      streamedText(["first"], { pauseMs: 200 }),
      toolCall({ name: "bash", input: { command: "ls" }, output: "broken", isError: true }),
      codemodeToolCall({ calls: [{ kind: "tool", name: "lookup", input: { key: "x" }, output: "nested" }] }),
      pruneToolCalls("PRUNED"),
      reply("DONE"),
    ));
    await send(fakePiPrompt(revealSteer()), "steer");
    await follower.endRun(turn, await engine.awaitTurn(turn));
    const failedTurn = await send(fakePiPrompt(failingTurn("provider down again")));
    await follower.endRun(failedTurn, await engine.awaitTurn(failedTurn));
    await follower.close();

    const delivered = events.filter((event) => event.type === "message_end").map((event) => event.message);
    expect(delivered).toEqual((await wholeMessages()).slice(earlierMessageCount));
    const endedCalls = events.filter((event) => event.type === "tool_execution_end").map((event) => event.toolName);
    expect(endedCalls).toEqual(["bash", "lookup", "codemode"]);

    const newItemCount = (await engine.transcript(thread)).items.length - earlierItemCount;
    expect(newItemCount).toBeLessThan(earlierItemCount);
    expect(noting.reads.longestPage).toBeLessThanOrEqual(newItemCount);
    expect(noting.reads.awaitedTurns).not.toContain(firstTurn);
    // Of the history's prices and prune nothing is recorded: only the prune of the followed turn.
    expect(await recordedPrices()).toEqual([]);
    expect((await readRunFacts("all")).contextChanges.map((change) => change.tool)).toEqual(["context_prune"]);
  },
  CODEMODE_AGENT,
);
