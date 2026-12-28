/**
 * The one reader of a session's entries (`agentSessionEntries`) on the Pi engine with harness-bridge's fake native
 * Pi: a thread's transcript in Pi's shapes, merged in time order with its session file's factory entries; and a followed
 * thread's events and run facts (`ThreadFollower`), how much of the thread it reads for them, that it cancels the
 * thread's dialogs, and when it writes the session's activity marker and news file.
 * - No launch is recorded here, so prices are counted in the unscoped facts' file: `readRunFacts` shows them on launches only
 */
import { expect, test } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { AgentContract } from "agent-definitions/contracts";
import type { Engine, HarnessId, ModelId, TurnId, TurnUsage } from "harness-bridge";
import { obj, str } from "harness-bridge/schema";
import { askDialog, busyUntilAborted, codemodeToolCall, compactContext, failingTurn, fakePiPrompt, pruneToolCalls, reply, revealSteer, streamedText, toolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { connectEngine } from "../base/engine.ts";
import { factoryHome } from "../base/home.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { agentConfigPath } from "../base/settings.ts";
import { readJsonl } from "../base/util.ts";
import { fakePiEngine, until } from "../base/base-test-kit.ts";
import { caseDir, useCoreFixture } from "../task/core-test-kit.ts";
import { recordSessionThread } from "./agent-runs.ts";
import { sessionUsage } from "./metrics.ts";
import type { PiEvent } from "../base/pi-events.ts";
import { readToolFailures } from "./tool-failures.ts";
import { agentSessionEntries, askThreadFor, threadActivityPath, ThreadFollower, threadNewsPath } from "./thread-transcript.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 60_000;
/** File times come from the kernel's coarse clock and may lie this far before `Date.now()`. */
const FILE_TIME_STEP_MS = 20;
const NO_AGENT = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

type Entry = Record<string, unknown>;
const messageOf = (entry: Entry) => entry.message as { role: string; stopReason?: string; content: { type: string; text?: string }[] };

const recordedPrices = async () => (await readJsonl<Entry>(join(factoryHome(), "run-facts", "unscoped.jsonl"))).filter((fact) => fact.fact === "prices");

const contextTokensOf = ({ inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens }: TurnUsage) => inputTokens + outputTokens + cacheReadTokens + cacheWriteTokens;

test(
  "a thread session's entries: its transcript as Pi messages between its file's factory entries, each turn's usage once, a failed turn ending in an error",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const engine = (await connectEngine(() => {}))!;
      const workspace = join(caseDir, "workspace");
      const session = { dir: join(caseDir, "task-session"), id: "task-session-id" };
      mkdirSync(workspace, { recursive: true });
      mkdirSync(session.dir, { recursive: true });
      const thread = (await engine.createSession({ agent: NO_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
      await recordSessionThread(session, thread);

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

      expect(existsSync(threadActivityPath(session.id))).toBe(false);
      expect(await askThreadFor(engine, session, TITLE, fakePiPrompt(reply('{"title":"ASIDE"}')), () => {})).toEqual({ title: "ASIDE" });
      expect(existsSync(threadActivityPath(session.id))).toBe(true);
      const afterAsking = await agentSessionEntries(session);
      expect(afterAsking.filter((entry) => entry.type === "message")).toEqual(entries.filter((entry) => entry.type === "message"));
      expect(sessionUsage(afterAsking).output).toBeGreaterThan(sessionUsage(entries).output);
      const logged: string[] = [];
      expect(await askThreadFor(engine, session, TITLE, fakePiPrompt(failingTurn("provider down")), (line) => logged.push(line))).toBeNull();
      expect(logged.join()).toContain("provider down");
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

const TITLE: AgentContract<{ title: string }> = {
  name: "title",
  description: "The title of the work.",
  schema: obj({ title: str() }),
};

test(
  "a thread asked for a contract's value: typed, nothing added to its conversation, its usage counted; null, logged, for an answer that does not fit",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const engine = (await connectEngine(() => {}))!;
      const workspace = join(caseDir, "workspace");
      const session = { dir: join(caseDir, "asked-session"), id: "asked-session-id" };
      mkdirSync(workspace, { recursive: true });
      mkdirSync(session.dir, { recursive: true });
      const thread = (await engine.createSession({ agent: NO_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
      await recordSessionThread(session, thread);
      await engine.awaitTurn(await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(reply("DONE")) }] }));
      const entries = await agentSessionEntries(session);
      const logged: string[] = [];
      const ask = (answer: string) => askThreadFor(engine, session, TITLE, fakePiPrompt(reply(answer)), (line) => logged.push(line));

      expect(await ask('{"title":"Changelog"}')).toEqual({ title: "Changelog" });
      const afterAsking = await agentSessionEntries(session);
      expect(afterAsking.filter((entry) => entry.type === "message")).toEqual(entries.filter((entry) => entry.type === "message"));
      expect(sessionUsage(afterAsking).output).toBeGreaterThan(sessionUsage(entries).output);
      expect(logged).toEqual([]);

      expect(await ask('{"title":1}')).toBeNull();
      expect(logged).toHaveLength(1);
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a followed turn of several requests: one message per request with its own usage, each event once and before the turn ended, its run facts recorded; a failed turn's usage counts",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const engine = (await connectEngine(() => {}))!;
      const workspace = join(caseDir, "workspace");
      const session = { dir: join(caseDir, "followed-session"), id: "followed-session-id" };
      mkdirSync(workspace, { recursive: true });
      mkdirSync(session.dir, { recursive: true });
      const agent = { ...NO_AGENT, extras: { extensions: [], codemode: true } };
      const thread = (await engine.createSession({ agent, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
      await recordSessionThread(session, thread);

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
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a dialog an extension opens in a followed thread is cancelled and the turn goes on to its end",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const engine = (await connectEngine(() => {}))!;
      const workspace = join(caseDir, "workspace");
      mkdirSync(workspace, { recursive: true });
      const thread = (await engine.createSession({ agent: NO_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
      const ask = () => engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(askDialog({ kind: "confirm", title: "Go on?", message: "" })) }] });
      const follow = () => ThreadFollower.follow(engine, thread, { agent: { session: "dialog-session-id", role: "scout", plan: null }, isNewThread: false, onEvent: () => {} });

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
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a turn an injection opened, whose model request fails, delivers its error once and leaves the next turn's requests counted",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const engine = (await connectEngine(() => {}))!;
      const workspace = join(caseDir, "workspace");
      mkdirSync(workspace, { recursive: true });
      const thread = (await engine.createSession({ agent: NO_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
      const events: PiEvent[] = [];
      const follower = await ThreadFollower.follow(engine, thread, { agent: { session: "injected-session-id", role: "scout", plan: null }, isNewThread: true, onEvent: (event) => void events.push(event) });
      const endRun = async (turn: TurnId) => follower.endRun(turn, await engine.awaitTurn(turn));
      const send = (text: string) => engine.send(thread, { message: [{ type: "text", text }] });
      await endRun(await send(fakePiPrompt(reply("ONE"))));

      const injection = await engine.injectContext(thread, { text: fakePiPrompt(failingTurn("provider down")), summary: "a notice", outcome: "info", source: { kind: "consumer", name: "test" }, react: true });
      await endRun((injection as { turn: TurnId }).turn);
      await endRun(await send(fakePiPrompt(reply("TWO"))));
      await follower.close();

      const answers = events.filter((event) => event.type === "message_end").map((event) => event.message as Entry).filter((message) => message.role === "assistant");
      expect(answers.map((message) => message.stopReason)).toEqual(["stop", "error", "stop"]);
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a follower does not read a running turn's delivered calls again",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const engine = (await connectEngine(() => {}))!;
      const workspace = join(caseDir, "workspace");
      mkdirSync(workspace, { recursive: true });
      const thread = (await engine.createSession({ agent: NO_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
      const noting = notingReads(engine);
      const events: PiEvent[] = [];
      const follower = await ThreadFollower.follow(noting.engine, thread, { agent: { session: "busy-session-id", role: "scout", plan: null }, isNewThread: true, onEvent: (event) => void events.push(event) });

      const calls = Array.from({ length: 20 }, (_, index) => toolCall({ name: "bash", input: { command: `echo ${index}` }, output: `${index}` }));
      const turn = await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(...calls, busyUntilAborted()) }] });
      await until(() => events.filter((event) => event.type === "tool_execution_end").length === calls.length);
      noting.reads.longestPage = 0;
      await engine.interrupt(thread);
      await follower.endRun(turn, await engine.awaitTurn(turn));
      await follower.close();

      expect(noting.reads.longestPage).toBeLessThan(calls.length);
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a follower writes its session's news file at the first news, again within its own interval, and when the run ends and it closes",
  async () => {
    const pi = fakePiEngine(caseDir);
    const activityIntervalMs = ENGINE_TEST_TIMEOUT_MS;
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const engine = (await connectEngine(() => {}))!;
      const workspace = join(caseDir, "workspace");
      mkdirSync(workspace, { recursive: true });
      const thread = (await engine.createSession({ agent: NO_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
      const newsPath = threadNewsPath("news-session-id");
      const writtenAt = () => statSync(newsPath).mtimeMs;
      const follower = await ThreadFollower.follow(engine, thread, { agent: { session: "news-session-id", role: "scout", plan: null }, isNewThread: false, onEvent: () => {}, activityIntervalMs });
      expect(existsSync(newsPath)).toBe(false);

      const calls = Array.from({ length: 20 }, (_, index) => toolCall({ name: "bash", input: { command: `echo ${index}` }, output: `${index}` }));
      const turn = await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(...calls, busyUntilAborted()) }] });
      const writes: number[] = [];
      await until(() => {
        if (existsSync(newsPath) && writes.at(-1) !== writtenAt()) writes.push(writtenAt());
        return writes.length > 1;
      });
      expect(writes[1] - writes[0]).toBeLessThan(activityIntervalMs);

      await engine.interrupt(thread);
      const result = await engine.awaitTurn(turn);
      const beforeRunEnd = Date.now();
      await follower.endRun(turn, result);
      expect(writtenAt()).toBeGreaterThan(beforeRunEnd - FILE_TIME_STEP_MS);
      await Bun.sleep(2 * FILE_TIME_STEP_MS);
      const beforeClose = Date.now();
      await follower.close();
      expect(writtenAt()).toBeGreaterThan(beforeClose - FILE_TIME_STEP_MS);
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a follower marks its session's activity at the first news, once per interval during a burst, and when the run ends and it closes",
  async () => {
    const pi = fakePiEngine(caseDir);
    const activityIntervalMs = 1000;
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const engine = (await connectEngine(() => {}))!;
      const workspace = join(caseDir, "workspace");
      mkdirSync(workspace, { recursive: true });
      const thread = (await engine.createSession({ agent: NO_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
      const markerPath = threadActivityPath("marked-session-id");
      const markedAt = () => statSync(markerPath).mtimeMs;
      const itemTimes = async () => (await engine.transcript(thread)).items.map((item) => Date.parse(item.at));

      const events: PiEvent[] = [];
      const follower = await ThreadFollower.follow(engine, thread, { agent: { session: "marked-session-id", role: "scout", plan: null }, isNewThread: false, onEvent: (event) => void events.push(event), activityIntervalMs });
      expect(existsSync(markerPath)).toBe(false);

      const calls = Array.from({ length: 20 }, (_, index) => toolCall({ name: "bash", input: { command: `echo ${index}` }, output: `${index}` }));
      const turn = await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(...calls, busyUntilAborted()) }] });
      const marks: number[] = [];
      await until(() => {
        if (existsSync(markerPath) && marks.at(-1) !== markedAt()) marks.push(markedAt());
        return marks.length > 1 && events.filter((event) => event.type === "tool_execution_end").length === calls.length;
      });
      const [firstNewsAt] = await itemTimes();
      expect(marks[0] - firstNewsAt).toBeLessThan(activityIntervalMs);
      // A mark's time is taken when its write is done, a little after the interval's start.
      const gaps = marks.slice(1).map((mark, index) => mark - marks[index]);
      expect(Math.min(...gaps)).toBeGreaterThan(activityIntervalMs / 2);
      await until(async () => markedAt() >= Math.max(...(await itemTimes())));

      await engine.interrupt(thread);
      const result = await engine.awaitTurn(turn);
      const beforeRunEnd = Date.now();
      await follower.endRun(turn, result);
      expect(markedAt()).toBeGreaterThan(beforeRunEnd - FILE_TIME_STEP_MS);
      await Bun.sleep(2 * FILE_TIME_STEP_MS);
      const beforeClose = Date.now();
      await follower.close();
      expect(markedAt()).toBeGreaterThan(beforeClose - FILE_TIME_STEP_MS);
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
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

test(
  "a follower of a thread with history reads only what is new, and delivers it as a whole read gives it: nested calls, a steer, a prune, a failed turn",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const engine = (await connectEngine(() => {}))!;
      const workspace = join(caseDir, "workspace");
      const session = { dir: join(caseDir, "long-session"), id: "long-session-id" };
      mkdirSync(workspace, { recursive: true });
      mkdirSync(session.dir, { recursive: true });
      const agent = { ...NO_AGENT, extras: { extensions: [], codemode: true } };
      const thread = (await engine.createSession({ agent, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
      await recordSessionThread(session, thread);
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
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);
