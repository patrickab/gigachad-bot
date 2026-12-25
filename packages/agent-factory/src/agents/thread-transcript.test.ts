/**
 * The one reader of a session's entries (`agentSessionEntries`) on the Pi engine with harness-bridge's fake native
 * Pi: a thread's transcript in Pi's shapes, merged in time order with its session file's factory entries; and a followed
 * thread's events and run facts (`ThreadFollower`).
 */
import { expect, test } from "bun:test";
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { HarnessId, ModelId, TurnUsage } from "harness-bridge";
import { busyUntilAborted, codemodeToolCall, compactContext, failingTurn, fakePiPrompt, reply, toolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { connectEngine } from "../base/engine.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { agentConfigPath } from "../base/settings.ts";
import { caseDir, fakePiEngine, until, useCoreFixture } from "../task/core-test-kit.ts";
import { recordSessionThread } from "./agent-runs.ts";
import { sessionUsage } from "./metrics.ts";
import type { PiEvent } from "../pool/pi-slot-host.ts";
import { readToolFailures } from "./tool-failures.ts";
import { agentSessionEntries, askThread, ThreadFollower } from "./thread-transcript.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 60_000;
const NO_AGENT = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

type Entry = Record<string, unknown>;
const messageOf = (entry: Entry) => entry.message as { role: string; stopReason?: string; content: { type: string; text?: string }[] };

test(
  "a thread session's entries: its transcript as Pi messages between its file's factory entries, each turn's usage once, a failed turn ending in an error",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: false }));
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

      expect(await askThread(engine, session, fakePiPrompt(reply("ASIDE")), () => {})).toBe("ASIDE");
      const afterAsking = await agentSessionEntries(session);
      expect(afterAsking.filter((entry) => entry.type === "message")).toEqual(entries.filter((entry) => entry.type === "message"));
      expect(sessionUsage(afterAsking).output).toBeGreaterThan(sessionUsage(entries).output);
      const logged: string[] = [];
      expect(await askThread(engine, session, fakePiPrompt(failingTurn("provider down")), (line) => logged.push(line))).toBeNull();
      expect(logged.join()).toContain("provider down");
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
      writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: false }));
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
      expect(facts.contextChanges.map((change) => change.tool)).toEqual(["compaction"]);
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);
