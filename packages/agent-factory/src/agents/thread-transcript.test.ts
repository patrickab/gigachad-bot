/**
 * The one reader of a session's entries (`agentSessionEntries`) on the Pi engine with harness-bridge's fake native
 * Pi: a thread's transcript in Pi's shapes, merged in time order with its session file's factory entries.
 */
import { expect, test } from "bun:test";
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { HarnessId, ModelId, TurnUsage } from "harness-bridge";
import { failingTurn, fakePiPrompt, reply } from "../../../harness-bridge/test/support/fakePi.ts";
import { connectEngine } from "../base/engine.ts";
import { agentConfigPath } from "../base/settings.ts";
import { caseDir, fakePiEngine, useCoreFixture } from "../task/core-test-kit.ts";
import { recordSessionThread } from "./agent-runs.ts";
import { sessionUsage } from "./metrics.ts";
import { agentSessionEntries, askThread } from "./thread-transcript.ts";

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
      expect(sessionUsage(entries)).toMatchObject({ input: turnUsage.inputTokens, output: turnUsage.outputTokens, cacheRead: turnUsage.cacheReadTokens });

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
